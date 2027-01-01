// AxlePhysics: solves 8 contact constraints at once with AVX2 + FMA.
// A split holds no two contacts that share a dynamic body, so eight solved together
// give the same result as one after another.
// WarmStartWide copies the constraints of each block into mWide (transposed for a full
// dynamic block, lane by lane otherwise) and prefetches the next block. The packed factors
// stay there until StoreWide writes the lambdas back; StoreWide also fills mWidePositions
// from the prefetched manifolds, which SolvePositionsWide solves from.

static_assert(ContactConstraintManager::MaxContactPoints == 4, "WideContacts assumes 4 contact points");

namespace
{

struct V3
{
	__m256	x, y, z;
};

static JPH_INLINE __m256 sDot(const V3 &inA, const V3 &inB)
{
	return _mm256_fmadd_ps(inA.x, inB.x, _mm256_fmadd_ps(inA.y, inB.y, _mm256_mul_ps(inA.z, inB.z)));
}

struct alignas(32) Lanes3
{
	float	x[8], y[8], z[8];
};

static JPH_INLINE V3 sSub(const V3 &inA, const V3 &inB)
{
	return { _mm256_sub_ps(inA.x, inB.x), _mm256_sub_ps(inA.y, inB.y), _mm256_sub_ps(inA.z, inB.z) };
}

// Transpose 8x8 floats: r[lane] holds the 8 components of that body (x y z pad x y z pad),
// after the transpose t[i] holds component i of lanes 0..7.
static JPH_INLINE void sTranspose8(__m256 r[8], __m256 t[8])
{
	__m256 m0 = _mm256_unpacklo_ps(r[0], r[1]);
	__m256 m1 = _mm256_unpackhi_ps(r[0], r[1]);
	__m256 m2 = _mm256_unpacklo_ps(r[2], r[3]);
	__m256 m3 = _mm256_unpackhi_ps(r[2], r[3]);
	__m256 m4 = _mm256_unpacklo_ps(r[4], r[5]);
	__m256 m5 = _mm256_unpackhi_ps(r[4], r[5]);
	__m256 m6 = _mm256_unpacklo_ps(r[6], r[7]);
	__m256 m7 = _mm256_unpackhi_ps(r[6], r[7]);

	__m256 s0 = _mm256_shuffle_ps(m0, m2, _MM_SHUFFLE(1, 0, 1, 0));
	__m256 s1 = _mm256_shuffle_ps(m0, m2, _MM_SHUFFLE(3, 2, 3, 2));
	__m256 s2 = _mm256_shuffle_ps(m1, m3, _MM_SHUFFLE(1, 0, 1, 0));
	__m256 s3 = _mm256_shuffle_ps(m1, m3, _MM_SHUFFLE(3, 2, 3, 2));
	__m256 s4 = _mm256_shuffle_ps(m4, m6, _MM_SHUFFLE(1, 0, 1, 0));
	__m256 s5 = _mm256_shuffle_ps(m4, m6, _MM_SHUFFLE(3, 2, 3, 2));
	__m256 s6 = _mm256_shuffle_ps(m5, m7, _MM_SHUFFLE(1, 0, 1, 0));
	__m256 s7 = _mm256_shuffle_ps(m5, m7, _MM_SHUFFLE(3, 2, 3, 2));

	t[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
	t[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
	t[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
	t[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
	t[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
	t[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
	t[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
	t[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

static JPH_INLINE void sLoadVelocities(const MotionProperties *const inMP[8], V3 &outLinear, V3 &outAngular)
{
	__m256 r[8];
	for (int i = 0; i < 8; ++i)
		r[i] = _mm256_loadu_ps(reinterpret_cast<const float *>(inMP[i]));
	__m256 t[8];
	sTranspose8(r, t);
	outLinear = { t[0], t[1], t[2] };
	outAngular = { t[4], t[5], t[6] };
}

static JPH_INLINE void sStoreVelocities(MotionProperties *const ioMP[8], uint32 inWriteMask, uint32 inLockedMask, const V3 &inLinear, const V3 &inAngular)
{
	if (inWriteMask == 0)
		return;
	__m256 t[8] = { inLinear.x, inLinear.y, inLinear.z, inLinear.z, inAngular.x, inAngular.y, inAngular.z, inAngular.z };
	__m256 r[8];
	sTranspose8(t, r);
	for (int i = 0; i < 8; ++i)
		if (inWriteMask & (1u << i))
			_mm256_storeu_ps(reinterpret_cast<float *>(ioMP[i]), r[i]);

	// Rare: bodies with locked axes. Setting a velocity again through Jolt clears those axes.
	if (inLockedMask != 0)
		for (int i = 0; i < 8; ++i)
			if (inLockedMask & (1u << i))
			{
				ioMP[i]->ApplyLinearVelocityStep(ioMP[i]->GetLinearVelocity());
				ioMP[i]->ApplyAngularVelocityStep(ioMP[i]->GetAngularVelocity());
			}
}

} // anonymous namespace

/// Eight contact constraints, one per lane. An unused lane and an inactive part are all zero, so they never produce an impulse.
struct alignas(32) ContactConstraintManager::WideContacts
{
	struct Part
	{
		float				effMass[8], lambda[8], bias[8];
		Lanes3				r1, i1, r2, i2;
	};

	struct Angular
	{
		float				effMass[8], lambda[8], bias[8];
		Lanes3				i1, i2;
	};

	struct Point
	{
		Part				part;
		float				distance[8];
	};

	Lanes3					n, t1, t2;
	float					invM1[8], invM2[8], friction[8];
	Body *					body1[8], *body2[8];								// Never null: an unused lane points to a zeroed dummy
	float					invScale1[8], invScale2[8];
	uint32					manifold[8];										// Cached manifold handle per lane
	uint32					count[8];											// Contact points per lane, 0 = unused lane
	Part					f1, f2;
	Angular					ang;
	Point					points[4];
	MotionProperties *		mp1[8];												// Never null: a body without velocity points to zeros
	MotionProperties *		mp2[8];
	uint32					write1, write2;										// Bit per lane: the body is dynamic, its velocity is written back
	uint32					locked1, locked2;									// Bit per lane: the body is dynamic and some of its axes are locked
	uint32					numPoints;											// Most contact points of any lane
	uint32					report;												// Bit per lane: ContactListener::OnContactSolved wants the impulses, see sUnpackReported
};

/// Eight position constraints, one per lane. Filled by StoreWide from the manifold being read there.
struct alignas(32) ContactConstraintManager::WidePositions
{
	Lanes3					diag1, diag2;									// Inverse inertia diagonal * inertia scale, zero unless dynamic
	float					rot1[4][8], rot2[4][8];							// MotionProperties inertia rotation: x y z w
	Lanes3					local1[4], local2[4];							// CachedContactPoint::mPosition1 / mPosition2 per contact point
	float					used[4][8];										// 1 where the lane has that contact point, else 0
	Body *					body1[8], *body2[8];							// Never null: an unused lane points to a zeroed dummy
	uint32					write1, write2;									// Bit per lane: the body is dynamic
	uint32					numPoints;										// Most contact points of any lane
	bool					scalar;											// A body of this block has locked axes: use the scalar solver
};

void ContactConstraintManager::PrepareWide(uint inNumBlocks)
{
	if (inNumBlocks > mWideCapacity)
	{
		if (mWide != nullptr)
			AlignedFree(mWide);
		if (mWidePositions != nullptr)
			AlignedFree(mWidePositions);
		mWideCapacity = inNumBlocks + inNumBlocks / 2;
		mWide = reinterpret_cast<WideContacts *>(AlignedAllocate(mWideCapacity * sizeof(WideContacts), 32));
		mWidePositions = reinterpret_cast<WidePositions *>(AlignedAllocate(mWideCapacity * sizeof(WidePositions), 32));
	}
}

template <EMotionType Type1, EMotionType Type2>
void ContactConstraintManager::sPackWide(WideContacts &ioWide, uint inLane, ContactConstraintBase &inConstraint)
{
	ContactConstraint<Type1, Type2> &constraint = static_cast<ContactConstraint<Type1, Type2> &>(inConstraint);
	const uint lane = inLane;

	ioWide.n.x[lane] = constraint.mWorldSpaceNormal.x;
	ioWide.n.y[lane] = constraint.mWorldSpaceNormal.y;
	ioWide.n.z[lane] = constraint.mWorldSpaceNormal.z;
	ioWide.t1.x[lane] = constraint.mWorldSpaceTangent1.x;
	ioWide.t1.y[lane] = constraint.mWorldSpaceTangent1.y;
	ioWide.t1.z[lane] = constraint.mWorldSpaceTangent1.z;
	ioWide.t2.x[lane] = constraint.mWorldSpaceTangent2.x;
	ioWide.t2.y[lane] = constraint.mWorldSpaceTangent2.y;
	ioWide.t2.z[lane] = constraint.mWorldSpaceTangent2.z;

	ioWide.invM1[lane] = (Type1 == EMotionType::Dynamic) ? constraint.mInvMass1 : 0.0f;
	ioWide.invM2[lane] = (Type2 == EMotionType::Dynamic) ? constraint.mInvMass2 : 0.0f;
	ioWide.friction[lane] = constraint.mCombinedFriction;
	ioWide.invScale1[lane] = constraint.mInvInertiaScale1;
	ioWide.invScale2[lane] = constraint.mInvInertiaScale2;
	ioWide.manifold[lane] = constraint.mCachedManifoldHandle;
	ioWide.count[lane] = constraint.mNumContactPoints;
	ioWide.body1[lane] = constraint.mBody1;
	ioWide.body2[lane] = constraint.mBody2;
	if (constraint.mNumContactPoints > ioWide.numPoints)
		ioWide.numPoints = constraint.mNumContactPoints;

	auto pack_part = [lane](WideContacts::Part &outPart, const ContactConstraintPart<Type1, Type2> &inPart) {
		if (inPart.mEffectiveMass == 0.0f)
			return;
		outPart.effMass[lane] = inPart.mEffectiveMass;
		outPart.lambda[lane] = inPart.mTotalLambda;
		outPart.bias[lane] = inPart.mBias;
		if constexpr (Type1 != EMotionType::Static)
		{
			outPart.r1.x[lane] = inPart.mR1PlusUxAxis.x;
			outPart.r1.y[lane] = inPart.mR1PlusUxAxis.y;
			outPart.r1.z[lane] = inPart.mR1PlusUxAxis.z;
		}
		if constexpr (Type1 == EMotionType::Dynamic)
		{
			outPart.i1.x[lane] = inPart.mInvI1_R1PlusUxAxis.x;
			outPart.i1.y[lane] = inPart.mInvI1_R1PlusUxAxis.y;
			outPart.i1.z[lane] = inPart.mInvI1_R1PlusUxAxis.z;
		}
		if constexpr (Type2 != EMotionType::Static)
		{
			outPart.r2.x[lane] = inPart.mR2xAxis.x;
			outPart.r2.y[lane] = inPart.mR2xAxis.y;
			outPart.r2.z[lane] = inPart.mR2xAxis.z;
		}
		if constexpr (Type2 == EMotionType::Dynamic)
		{
			outPart.i2.x[lane] = inPart.mInvI2_R2xAxis.x;
			outPart.i2.y[lane] = inPart.mInvI2_R2xAxis.y;
			outPart.i2.z[lane] = inPart.mInvI2_R2xAxis.z;
		}
	};

	pack_part(ioWide.f1, constraint.mFrictionConstraint1);
	pack_part(ioWide.f2, constraint.mFrictionConstraint2);

	if (constraint.mAngularFrictionConstraint.mEffectiveMass != 0.0f)
	{
		WideContacts::Angular &ang = ioWide.ang;
		ang.effMass[lane] = constraint.mAngularFrictionConstraint.mEffectiveMass;
		ang.lambda[lane] = constraint.mAngularFrictionConstraint.mTotalLambda;
		ang.bias[lane] = constraint.mAngularFrictionConstraint.mBias;
		if constexpr (Type1 == EMotionType::Dynamic)
		{
			ang.i1.x[lane] = constraint.mAngularFrictionConstraint.mInvI1_Axis.x;
			ang.i1.y[lane] = constraint.mAngularFrictionConstraint.mInvI1_Axis.y;
			ang.i1.z[lane] = constraint.mAngularFrictionConstraint.mInvI1_Axis.z;
		}
		if constexpr (Type2 == EMotionType::Dynamic)
		{
			ang.i2.x[lane] = constraint.mAngularFrictionConstraint.mInvI2_Axis.x;
			ang.i2.y[lane] = constraint.mAngularFrictionConstraint.mInvI2_Axis.y;
			ang.i2.z[lane] = constraint.mAngularFrictionConstraint.mInvI2_Axis.z;
		}
	}

	for (uint32 p = 0; p < constraint.mNumContactPoints; ++p)
	{
		WideContacts::Point &point = ioWide.points[p];
		pack_part(point.part, constraint.mContactPoints[p].mNonPenetrationConstraint);
		point.distance[lane] = constraint.mContactPoints[p].mDistanceToFrictionCenter;
	}

	if constexpr (Type1 != EMotionType::Static)
	{
		ioWide.mp1[lane] = constraint.mBody1->GetMotionPropertiesUnchecked();
		if constexpr (Type1 == EMotionType::Dynamic)
		{
			ioWide.write1 |= 1u << lane;
			if (ioWide.mp1[lane]->GetAllowedDOFs() != EAllowedDOFs::All)
				ioWide.locked1 |= 1u << lane;
		}
	}
	if constexpr (Type2 != EMotionType::Static)
	{
		ioWide.mp2[lane] = constraint.mBody2->GetMotionPropertiesUnchecked();
		if constexpr (Type2 == EMotionType::Dynamic)
		{
			ioWide.write2 |= 1u << lane;
			if (ioWide.mp2[lane]->GetAllowedDOFs() != EAllowedDOFs::All)
				ioWide.locked2 |= 1u << lane;
		}
	}
}

template <EMotionType Type1, EMotionType Type2>
void ContactConstraintManager::sUnpackReported(const WideContacts &inWide, uint inLane, ContactConstraintBase &ioConstraint)
{
	ContactConstraint<Type1, Type2> &constraint = static_cast<ContactConstraint<Type1, Type2> &>(ioConstraint);
	constraint.mFrictionConstraint1.mTotalLambda = inWide.f1.lambda[inLane];
	constraint.mFrictionConstraint2.mTotalLambda = inWide.f2.lambda[inLane];
	constraint.mAngularFrictionConstraint.mTotalLambda = inWide.ang.lambda[inLane];
	for (uint32 p = 0; p < constraint.mNumContactPoints; ++p)
		constraint.mContactPoints[p].mNonPenetrationConstraint.mTotalLambda = inWide.points[p].part.lambda[inLane];
}

void ContactConstraintManager::UnpackReported(const WideContacts &inWide, const uint32 *inBlockBegin) const
{
	using UnpackFunc = void (*)(const WideContacts &, uint, ContactConstraintBase &);
	static const UnpackFunc table[3][3] = {
		{ nullptr, nullptr, &sUnpackReported<EMotionType::Static, EMotionType::Dynamic> },
		{ nullptr, nullptr, &sUnpackReported<EMotionType::Kinematic, EMotionType::Dynamic> },
		{ &sUnpackReported<EMotionType::Dynamic, EMotionType::Static>,
		  &sUnpackReported<EMotionType::Dynamic, EMotionType::Kinematic>,
		  &sUnpackReported<EMotionType::Dynamic, EMotionType::Dynamic> }
	};

	for (uint32 lane = 0; lane < 8; ++lane)
		if (inWide.report & (1u << lane))
		{
			ContactConstraintBase &constraint = *reinterpret_cast<ContactConstraintBase *>(mConstraints + inBlockBegin[lane]);
			table[(int)constraint.mBody1->GetMotionType()][(int)constraint.mBody2->GetMotionType()](inWide, lane, constraint);
		}
}

void ContactConstraintManager::WarmStartWide(const uint32 *inBegin, const uint32 *inEnd, uint32 inBlock, float inRatio)
{
	if (inBegin >= inEnd)
		return;

	using PackFunc = void (*)(WideContacts &, uint, ContactConstraintBase &);
	static const PackFunc table[3][3] = {
		{ nullptr, nullptr, &sPackWide<EMotionType::Static, EMotionType::Dynamic> },
		{ nullptr, nullptr, &sPackWide<EMotionType::Kinematic, EMotionType::Dynamic> },
		{ &sPackWide<EMotionType::Dynamic, EMotionType::Static>,
		  &sPackWide<EMotionType::Dynamic, EMotionType::Kinematic>,
		  &sPackWide<EMotionType::Dynamic, EMotionType::Dynamic> }
	};

	// Pack a full block of dynamic contacts: load 8 lanes and transpose into the wide vectors
	auto sPackBlockDynamic = [](WideContacts &outWide, ContactConstraintBase *const *inConstraints)
	{
		const __m256 zero = _mm256_setzero_ps();
		ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic> *constraints[8];
		for (int i = 0; i < 8; ++i)
			constraints[i] = static_cast<ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic> *>(inConstraints[i]);

		// Base: normal, tangents, friction, inverse masses and scales, manifold handle, contact count
		__m256i counts;
		{
			__m256 r0[8], r1[8];
			for (int i = 0; i < 8; ++i)
			{
				const ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic> &constraint = *constraints[i];
				const float *base = reinterpret_cast<const float *>(&constraint.mWorldSpaceNormal);
				r0[i] = _mm256_loadu_ps(base);
				r1[i] = _mm256_loadu_ps(base + 8);
				outWide.body1[i] = constraint.mBody1;
				outWide.body2[i] = constraint.mBody2;
			}
			__m256 t0[8], t1[8];
			sTranspose8(r0, t0);
			sTranspose8(r1, t1);
			_mm256_store_ps(outWide.n.x, t0[0]);
			_mm256_store_ps(outWide.n.y, t0[1]);
			_mm256_store_ps(outWide.n.z, t0[2]);
			_mm256_store_ps(outWide.t1.x, t0[3]);
			_mm256_store_ps(outWide.t1.y, t0[4]);
			_mm256_store_ps(outWide.t1.z, t0[5]);
			_mm256_store_ps(outWide.t2.x, t0[6]);
			_mm256_store_ps(outWide.t2.y, t0[7]);
			_mm256_store_ps(outWide.t2.z, t1[0]);
			_mm256_store_ps(outWide.friction, t1[1]);
			_mm256_store_ps(outWide.invM1, t1[2]);
			_mm256_store_ps(outWide.invScale1, t1[3]);
			_mm256_store_ps(outWide.invM2, t1[4]);
			_mm256_store_ps(outWide.invScale2, t1[5]);
			_mm256_store_ps(reinterpret_cast<float *>(outWide.manifold), t1[6]);
			_mm256_store_ps(reinterpret_cast<float *>(outWide.count), t1[7]);
			counts = _mm256_castps_si256(t1[7]);
		}

		outWide.write1 = 0xff;
		outWide.write2 = 0xff;
		outWide.locked1 = 0;
		outWide.locked2 = 0;
		uint32 num_points = 0;
		for (int i = 0; i < 8; ++i)
		{
			const ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic> &constraint = *constraints[i];
			outWide.mp1[i] = constraint.mBody1->GetMotionPropertiesUnchecked();
			outWide.mp2[i] = constraint.mBody2->GetMotionPropertiesUnchecked();
			if (outWide.mp1[i]->GetAllowedDOFs() != EAllowedDOFs::All)
				outWide.locked1 |= 1u << i;
			if (outWide.mp2[i]->GetAllowedDOFs() != EAllowedDOFs::All)
				outWide.locked2 |= 1u << i;
			if (constraint.mNumContactPoints > num_points)
				num_points = constraint.mNumContactPoints;
		}
		outWide.numPoints = num_points;

		// Store a part, zero where its effective mass is zero or the point is not there
		auto store_part = [](WideContacts::Part &outPart, const __m256 *t0, const __m256 *t1, __m256 inMask)
		{
			_mm256_store_ps(outPart.effMass, _mm256_and_ps(t0[0], inMask));
			_mm256_store_ps(outPart.lambda, _mm256_and_ps(t0[1], inMask));
			_mm256_store_ps(outPart.bias, _mm256_and_ps(t1[6], inMask));
			_mm256_store_ps(outPart.r1.x, _mm256_and_ps(t0[2], inMask));
			_mm256_store_ps(outPart.r1.y, _mm256_and_ps(t0[3], inMask));
			_mm256_store_ps(outPart.r1.z, _mm256_and_ps(t0[4], inMask));
			_mm256_store_ps(outPart.i1.x, _mm256_and_ps(t0[5], inMask));
			_mm256_store_ps(outPart.i1.y, _mm256_and_ps(t0[6], inMask));
			_mm256_store_ps(outPart.i1.z, _mm256_and_ps(t0[7], inMask));
			_mm256_store_ps(outPart.r2.x, _mm256_and_ps(t1[0], inMask));
			_mm256_store_ps(outPart.r2.y, _mm256_and_ps(t1[1], inMask));
			_mm256_store_ps(outPart.r2.z, _mm256_and_ps(t1[2], inMask));
			_mm256_store_ps(outPart.i2.x, _mm256_and_ps(t1[3], inMask));
			_mm256_store_ps(outPart.i2.y, _mm256_and_ps(t1[4], inMask));
			_mm256_store_ps(outPart.i2.z, _mm256_and_ps(t1[5], inMask));
		};

		// 16 floats per lane, two transposes
		auto load_part = [zero, &store_part](WideContacts::Part &outPart, const float *const inFloats[8])
		{
			__m256 r[8];
			for (int i = 0; i < 8; ++i)
				r[i] = _mm256_loadu_ps(inFloats[i]);
			__m256 t0[8];
			sTranspose8(r, t0);
			for (int i = 0; i < 8; ++i)
				r[i] = _mm256_loadu_ps(inFloats[i] + 8);
			__m256 t1[8];
			sTranspose8(r, t1);
			store_part(outPart, t0, t1, _mm256_cmp_ps(t0[0], zero, _CMP_NEQ_OQ));
		};

		// Friction parts
		{
			const float *floats1[8], *floats2[8];
			for (int i = 0; i < 8; ++i)
			{
				floats1[i] = reinterpret_cast<const float *>(&constraints[i]->mFrictionConstraint1);
				floats2[i] = reinterpret_cast<const float *>(&constraints[i]->mFrictionConstraint2);
			}
			load_part(outWide.f1, floats1);
			load_part(outWide.f2, floats2);
		}

		// Contact points: lanes without that point are zero
		{
			for (uint32 p = 0; p < num_points; ++p)
			{
				const __m256 point_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(counts, _mm256_set1_epi32((int)p)));
				__m256 r0[8], r1[8];
				for (int i = 0; i < 8; ++i)
				{
					const float *point = reinterpret_cast<const float *>(&constraints[i]->mContactPoints[p]);
					r0[i] = _mm256_loadu_ps(point);
					r1[i] = _mm256_loadu_ps(point + 8);
				}
				__m256 t0[8], t1[8];
				sTranspose8(r0, t0);
				sTranspose8(r1, t1);
				const __m256 mask = _mm256_and_ps(_mm256_cmp_ps(t0[0], zero, _CMP_NEQ_OQ), point_mask);
				store_part(outWide.points[p].part, t0, t1, mask);
				_mm256_store_ps(outWide.points[p].distance, _mm256_and_ps(t1[7], point_mask));
			}
		}

		// Angular friction: 8 floats transposed, bias gathered with scalar loads
		{
			__m256 r[8];
			alignas(32) float bias[8];
			for (int i = 0; i < 8; ++i)
			{
				const ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic> &constraint = *constraints[i];
				r[i] = _mm256_loadu_ps(reinterpret_cast<const float *>(&constraint.mAngularFrictionConstraint));
				bias[i] = constraint.mAngularFrictionConstraint.mBias;
			}
			__m256 t[8];
			sTranspose8(r, t);
			const __m256 mask = _mm256_cmp_ps(t[0], zero, _CMP_NEQ_OQ);
			_mm256_store_ps(outWide.ang.effMass, _mm256_and_ps(t[0], mask));
			_mm256_store_ps(outWide.ang.lambda, _mm256_and_ps(t[1], mask));
			_mm256_store_ps(outWide.ang.bias, _mm256_and_ps(_mm256_load_ps(bias), mask));
			_mm256_store_ps(outWide.ang.i1.x, _mm256_and_ps(t[2], mask));
			_mm256_store_ps(outWide.ang.i1.y, _mm256_and_ps(t[3], mask));
			_mm256_store_ps(outWide.ang.i1.z, _mm256_and_ps(t[4], mask));
			_mm256_store_ps(outWide.ang.i2.x, _mm256_and_ps(t[5], mask));
			_mm256_store_ps(outWide.ang.i2.y, _mm256_and_ps(t[6], mask));
			_mm256_store_ps(outWide.ang.i2.z, _mm256_and_ps(t[7], mask));
		}
	};

	const uint32 num_items = uint32(inEnd - inBegin);
	const uint32 num_blocks = (num_items + 7) / 8;

	// All lanes are read, also those that get no contact or whose body is static
	alignas(32) static const float cZeroVelocity[8] = {};
	MotionProperties *const zero = reinterpret_cast<MotionProperties *>(const_cast<float *>(cZeroVelocity));
	alignas(32) static const float cZeroBody[8] = {};
	Body *const dummy_body = reinterpret_cast<Body *>(const_cast<float *>(cZeroBody));

	const uint32 max_constraint_size = uint32(sizeof(ContactConstraint<EMotionType::Dynamic, EMotionType::Dynamic>) + 3 * sizeof(WorldContactPoint<EMotionType::Dynamic, EMotionType::Dynamic>));
	const __m256 ratio = _mm256_set1_ps(inRatio);

	for (uint32 b = 0; b < num_blocks; ++b)
	{
		// Prefetch all lines of the constraints of the next block
		if (b + 1 < num_blocks)
		{
			const uint32 next_begin = (b + 1) * 8;
			const uint32 next_count = min<uint32>(8, num_items - next_begin);
			for (uint32 lane = 0; lane < next_count; ++lane)
			{
				const uint8 *constraint = mConstraints + inBegin[next_begin + lane];
				for (uint32 off = 0; off < max_constraint_size; off += 64)
					PrefetchL1(constraint + off);
			}
		}

		WideContacts &wide = mWide[inBlock + b];
		const uint32 block_begin = b * 8;
		const uint32 block_count = min<uint32>(8, num_items - block_begin);
		ContactConstraintBase *constraints[8];
		bool all_dynamic = block_count == 8;
		for (uint32 lane = 0; lane < 8; ++lane)
		{
			if (lane < block_count)
			{
				constraints[lane] = reinterpret_cast<ContactConstraintBase *>(mConstraints + inBegin[block_begin + lane]);
				if (constraints[lane]->mBody1->GetMotionType() != EMotionType::Dynamic || constraints[lane]->mBody2->GetMotionType() != EMotionType::Dynamic)
					all_dynamic = false;
			}
			else
				constraints[lane] = nullptr;
		}

		if (all_dynamic)
			sPackBlockDynamic(wide, constraints);
		else
		{
			memset(&wide, 0, sizeof(WideContacts));
			for (uint32 lane = 0; lane < 8; ++lane)
			{
				wide.mp1[lane] = wide.mp2[lane] = zero;
				wide.body1[lane] = wide.body2[lane] = dummy_body;
			}
			for (uint32 lane = 0; lane < block_count; ++lane)
			{
				ContactConstraintBase &constraint = *constraints[lane];
				table[(int)constraint.mBody1->GetMotionType()][(int)constraint.mBody2->GetMotionType()](wide, lane, constraint);
			}
		}

		wide.report = 0;
		for (uint32 lane = 0; lane < block_count; ++lane)
			wide.report |= uint32(constraints[lane]->mReportContactSolved) << lane;

		V3 v1, w1, v2, w2;
		sLoadVelocities(wide.mp1, v1, w1);
		sLoadVelocities(wide.mp2, v2, w2);

		const __m256 invM1 = _mm256_load_ps(wide.invM1);
		const __m256 invM2 = _mm256_load_ps(wide.invM2);

		auto warm_apply = [invM1, invM2, ratio, &v1, &w1, &v2, &w2](WideContacts::Part &ioPart, const Lanes3 &inAxis) {
			__m256 lambda = _mm256_mul_ps(_mm256_load_ps(ioPart.lambda), ratio);
			_mm256_store_ps(ioPart.lambda, lambda);
			const __m256 d1 = _mm256_mul_ps(lambda, invM1);
			const __m256 d2 = _mm256_mul_ps(lambda, invM2);
			const __m256 ax = _mm256_load_ps(inAxis.x);
			const __m256 ay = _mm256_load_ps(inAxis.y);
			const __m256 az = _mm256_load_ps(inAxis.z);
			v1.x = _mm256_fnmadd_ps(d1, ax, v1.x);
			v1.y = _mm256_fnmadd_ps(d1, ay, v1.y);
			v1.z = _mm256_fnmadd_ps(d1, az, v1.z);
			w1.x = _mm256_fnmadd_ps(lambda, _mm256_load_ps(ioPart.i1.x), w1.x);
			w1.y = _mm256_fnmadd_ps(lambda, _mm256_load_ps(ioPart.i1.y), w1.y);
			w1.z = _mm256_fnmadd_ps(lambda, _mm256_load_ps(ioPart.i1.z), w1.z);
			v2.x = _mm256_fmadd_ps(d2, ax, v2.x);
			v2.y = _mm256_fmadd_ps(d2, ay, v2.y);
			v2.z = _mm256_fmadd_ps(d2, az, v2.z);
			w2.x = _mm256_fmadd_ps(lambda, _mm256_load_ps(ioPart.i2.x), w2.x);
			w2.y = _mm256_fmadd_ps(lambda, _mm256_load_ps(ioPart.i2.y), w2.y);
			w2.z = _mm256_fmadd_ps(lambda, _mm256_load_ps(ioPart.i2.z), w2.z);
		};

		warm_apply(wide.f1, wide.t1);
		warm_apply(wide.f2, wide.t2);

		{
			__m256 lambda = _mm256_mul_ps(_mm256_load_ps(wide.ang.lambda), ratio);
			_mm256_store_ps(wide.ang.lambda, lambda);
			w1.x = _mm256_fnmadd_ps(lambda, _mm256_load_ps(wide.ang.i1.x), w1.x);
			w1.y = _mm256_fnmadd_ps(lambda, _mm256_load_ps(wide.ang.i1.y), w1.y);
			w1.z = _mm256_fnmadd_ps(lambda, _mm256_load_ps(wide.ang.i1.z), w1.z);
			w2.x = _mm256_fmadd_ps(lambda, _mm256_load_ps(wide.ang.i2.x), w2.x);
			w2.y = _mm256_fmadd_ps(lambda, _mm256_load_ps(wide.ang.i2.y), w2.y);
			w2.z = _mm256_fmadd_ps(lambda, _mm256_load_ps(wide.ang.i2.z), w2.z);
		}

		for (uint32 p = 0; p < wide.numPoints; ++p)
			warm_apply(wide.points[p].part, wide.n);

		if (wide.report != 0)
			UnpackReported(wide, inBegin + block_begin);

		sStoreVelocities(wide.mp1, wide.write1, wide.locked1, v1, w1);
		sStoreVelocities(wide.mp2, wide.write2, wide.locked2, v2, w2);
	}
}

namespace
{

static JPH_INLINE void sApplyPart(const ContactConstraintManager::WideContacts::Part &inPart, const Lanes3 &inAxis, __m256 inD, __m256 inInvM1, __m256 inInvM2, V3 &ioV1, V3 &ioW1, V3 &ioV2, V3 &ioW2)
{
	const __m256 d1 = _mm256_mul_ps(inD, inInvM1);
	const __m256 d2 = _mm256_mul_ps(inD, inInvM2);
	const __m256 ax = _mm256_load_ps(inAxis.x);
	const __m256 ay = _mm256_load_ps(inAxis.y);
	const __m256 az = _mm256_load_ps(inAxis.z);
	ioV1.x = _mm256_fnmadd_ps(d1, ax, ioV1.x);
	ioV1.y = _mm256_fnmadd_ps(d1, ay, ioV1.y);
	ioV1.z = _mm256_fnmadd_ps(d1, az, ioV1.z);
	ioW1.x = _mm256_fnmadd_ps(inD, _mm256_load_ps(inPart.i1.x), ioW1.x);
	ioW1.y = _mm256_fnmadd_ps(inD, _mm256_load_ps(inPart.i1.y), ioW1.y);
	ioW1.z = _mm256_fnmadd_ps(inD, _mm256_load_ps(inPart.i1.z), ioW1.z);
	ioV2.x = _mm256_fmadd_ps(d2, ax, ioV2.x);
	ioV2.y = _mm256_fmadd_ps(d2, ay, ioV2.y);
	ioV2.z = _mm256_fmadd_ps(d2, az, ioV2.z);
	ioW2.x = _mm256_fmadd_ps(inD, _mm256_load_ps(inPart.i2.x), ioW2.x);
	ioW2.y = _mm256_fmadd_ps(inD, _mm256_load_ps(inPart.i2.y), ioW2.y);
	ioW2.z = _mm256_fmadd_ps(inD, _mm256_load_ps(inPart.i2.z), ioW2.z);
}

static JPH_INLINE __m256 sTotalPart(const ContactConstraintManager::WideContacts::Part &inPart, const Lanes3 &inAxis, const V3 &inV1, const V3 &inW1, const V3 &inV2, const V3 &inW2)
{
	const V3 axis = { _mm256_load_ps(inAxis.x), _mm256_load_ps(inAxis.y), _mm256_load_ps(inAxis.z) };
	const V3 rel = sSub(inV1, inV2);
	__m256 jv = sDot(axis, rel);
	jv = _mm256_fmadd_ps(_mm256_load_ps(inPart.r1.x), inW1.x, jv);
	jv = _mm256_fmadd_ps(_mm256_load_ps(inPart.r1.y), inW1.y, jv);
	jv = _mm256_fmadd_ps(_mm256_load_ps(inPart.r1.z), inW1.z, jv);
	jv = _mm256_fnmadd_ps(_mm256_load_ps(inPart.r2.x), inW2.x, jv);
	jv = _mm256_fnmadd_ps(_mm256_load_ps(inPart.r2.y), inW2.y, jv);
	jv = _mm256_fnmadd_ps(_mm256_load_ps(inPart.r2.z), inW2.z, jv);
	return _mm256_fmadd_ps(_mm256_load_ps(inPart.effMass), _mm256_sub_ps(jv, _mm256_load_ps(inPart.bias)), _mm256_load_ps(inPart.lambda));
}

} // anonymous namespace

void ContactConstraintManager::SolveWide(const uint32 *inBegin, const uint32 *inEnd, uint32 inBlock)
{
	const uint32 num_items = uint32(inEnd - inBegin);
	const uint32 num_blocks = (num_items + 7) / 8;

	for (uint32 b = 0; b < num_blocks; ++b)
	{
		WideContacts &wide = mWide[inBlock + b];
		if (b + 1 < num_blocks)
		{
			WideContacts &next_wide = mWide[inBlock + b + 1];
			for (int i = 0; i < 8; ++i)
			{
				PrefetchL1(next_wide.mp1[i]);
				PrefetchL1(next_wide.mp2[i]);
			}
		}

		V3 v1, w1, v2, w2;
		sLoadVelocities(wide.mp1, v1, w1);
		sLoadVelocities(wide.mp2, v2, w2);

		const __m256 invM1 = _mm256_load_ps(wide.invM1);
		const __m256 invM2 = _mm256_load_ps(wide.invM2);
		const __m256 friction = _mm256_load_ps(wide.friction);

		__m256 max_lin = _mm256_setzero_ps();
		__m256 max_ang = _mm256_setzero_ps();
		for (uint32 p = 0; p < wide.numPoints; ++p)
		{
			const __m256 lambda = _mm256_load_ps(wide.points[p].part.lambda);
			max_lin = _mm256_add_ps(max_lin, lambda);
			max_ang = _mm256_fmadd_ps(_mm256_load_ps(wide.points[p].distance), lambda, max_ang);
		}
		max_lin = _mm256_mul_ps(max_lin, friction);
		max_ang = _mm256_mul_ps(max_ang, friction);

		__m256 lambda1 = sTotalPart(wide.f1, wide.t1, v1, w1, v2, w2);
		__m256 lambda2 = sTotalPart(wide.f2, wide.t2, v1, w1, v2, w2);
		{
			__m256 sq = _mm256_fmadd_ps(lambda1, lambda1, _mm256_mul_ps(lambda2, lambda2));
			__m256 limit = _mm256_fmadd_ps(max_lin, max_lin, _mm256_set1_ps(FLT_MIN));
			__m256 denom = _mm256_max_ps(sq, _mm256_set1_ps(FLT_MIN));
			__m256 scaled = _mm256_div_ps(max_lin, _mm256_sqrt_ps(denom));
			__m256 mask = _mm256_cmp_ps(sq, limit, _CMP_GT_OQ);
			__m256 scale = _mm256_blendv_ps(_mm256_set1_ps(1.0f), scaled, mask);
			lambda1 = _mm256_mul_ps(lambda1, scale);
			lambda2 = _mm256_mul_ps(lambda2, scale);
		}
		{
			const __m256 old1 = _mm256_load_ps(wide.f1.lambda);
			const __m256 d1 = _mm256_sub_ps(lambda1, old1);
			_mm256_store_ps(wide.f1.lambda, lambda1);
			sApplyPart(wide.f1, wide.t1, d1, invM1, invM2, v1, w1, v2, w2);
		}
		{
			const __m256 old2 = _mm256_load_ps(wide.f2.lambda);
			const __m256 d2 = _mm256_sub_ps(lambda2, old2);
			_mm256_store_ps(wide.f2.lambda, lambda2);
			sApplyPart(wide.f2, wide.t2, d2, invM1, invM2, v1, w1, v2, w2);
		}

		{
			const V3 n = { _mm256_load_ps(wide.n.x), _mm256_load_ps(wide.n.y), _mm256_load_ps(wide.n.z) };
			__m256 jv = sDot(n, sSub(w1, w2));
			__m256 total = _mm256_fmadd_ps(_mm256_load_ps(wide.ang.effMass), _mm256_sub_ps(jv, _mm256_load_ps(wide.ang.bias)), _mm256_load_ps(wide.ang.lambda));
			total = _mm256_max_ps(_mm256_min_ps(total, max_ang), _mm256_sub_ps(_mm256_setzero_ps(), max_ang));
			const __m256 old_ang = _mm256_load_ps(wide.ang.lambda);
			const __m256 d = _mm256_sub_ps(total, old_ang);
			_mm256_store_ps(wide.ang.lambda, total);
			w1.x = _mm256_fnmadd_ps(d, _mm256_load_ps(wide.ang.i1.x), w1.x);
			w1.y = _mm256_fnmadd_ps(d, _mm256_load_ps(wide.ang.i1.y), w1.y);
			w1.z = _mm256_fnmadd_ps(d, _mm256_load_ps(wide.ang.i1.z), w1.z);
			w2.x = _mm256_fmadd_ps(d, _mm256_load_ps(wide.ang.i2.x), w2.x);
			w2.y = _mm256_fmadd_ps(d, _mm256_load_ps(wide.ang.i2.y), w2.y);
			w2.z = _mm256_fmadd_ps(d, _mm256_load_ps(wide.ang.i2.z), w2.z);
		}

		for (uint32 p = 0; p < wide.numPoints; ++p)
		{
			WideContacts::Part &part = wide.points[p].part;
			__m256 total = sTotalPart(part, wide.n, v1, w1, v2, w2);
			total = _mm256_max_ps(total, _mm256_setzero_ps());
			const __m256 old = _mm256_load_ps(part.lambda);
			const __m256 d = _mm256_sub_ps(total, old);
			_mm256_store_ps(part.lambda, total);
			sApplyPart(part, wide.n, d, invM1, invM2, v1, w1, v2, w2);
		}

		// Here and not in StoreWide: once the batch is marked as processed, another thread may report the contacts
		if (wide.report != 0)
			UnpackReported(wide, inBegin + b * 8);

		sStoreVelocities(wide.mp1, wide.write1, wide.locked1, v1, w1);
		sStoreVelocities(wide.mp2, wide.write2, wide.locked2, v2, w2);
	}
}

void ContactConstraintManager::StoreWide(const uint32 *inBegin, const uint32 *inEnd, uint32 inBlock) const
{
	const uint32 num_items = uint32(inEnd - inBegin);
	const uint32 num_blocks = (num_items + 7) / 8;
	const __m256i mask7 = _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, -1, 0);

	for (uint32 b = 0; b < num_blocks; ++b)
	{
		// Prefetch the manifolds of the next block
		if (b + 1 < num_blocks)
		{
			const WideContacts &next_wide = mWide[inBlock + b + 1];
			for (uint32 lane = 0; lane < 8; ++lane)
				if (next_wide.count[lane] != 0)
				{
					const CachedManifold &manifold = mWriteCache->FromHandle(next_wide.manifold[lane])->GetValue();
					PrefetchL1(&manifold);
					PrefetchL1(reinterpret_cast<const uint8 *>(&manifold) + 64);
					PrefetchL1(reinterpret_cast<const uint8 *>(&manifold) + 128);
				}
		}

		const WideContacts &wide = mWide[inBlock + b];
		WidePositions &wpos = mWidePositions[inBlock + b];
		wpos.write1 = wide.write1;
		wpos.write2 = wide.write2;
		wpos.numPoints = wide.numPoints;
		wpos.scalar = (wide.locked1 | wide.locked2) != 0;
		for (uint32 lane = 0; lane < 8; ++lane)
		{
			wpos.body1[lane] = wide.body1[lane];
			wpos.body2[lane] = wide.body2[lane];
		}

		// Write the lambdas back and keep the manifolds for the position copy
		CachedManifold *manifolds[8] = {};
		for (uint32 lane = 0; lane < 8; ++lane)
		{
			const uint32 count = wide.count[lane];
			if (count == 0)
				continue;
			CachedManifold &manifold = mWriteCache->FromHandle(wide.manifold[lane])->GetValue();
			manifolds[lane] = &manifold;
			for (uint32 p = 0; p < count; ++p)
				manifold.mContactPoints[p].mNonPenetrationLambda = wide.points[p].part.lambda[lane];
			manifold.mFrictionLambda[0] = wide.f1.lambda[lane];
			manifold.mFrictionLambda[1] = wide.f2.lambda[lane];
			manifold.mAngularFrictionLambda = wide.ang.lambda[lane];
		}

		// Contact positions: 7 floats per lane, transposed
		for (uint32 p = 0; p < wide.numPoints; ++p)
		{
			__m256 r[8];
			alignas(32) float used[8];
			for (uint32 lane = 0; lane < 8; ++lane)
			{
				const bool has_point = p < wide.count[lane];
				used[lane] = has_point ? 1.0f : 0.0f;
				if (has_point)
					r[lane] = _mm256_maskload_ps(reinterpret_cast<const float *>(&manifolds[lane]->mContactPoints[p]), mask7);
				else
					r[lane] = _mm256_setzero_ps();
			}
			_mm256_store_ps(wpos.used[p], _mm256_load_ps(used));
			__m256 t[8];
			sTranspose8(r, t);
			_mm256_store_ps(wpos.local1[p].x, t[0]);
			_mm256_store_ps(wpos.local1[p].y, t[1]);
			_mm256_store_ps(wpos.local1[p].z, t[2]);
			_mm256_store_ps(wpos.local2[p].x, t[3]);
			_mm256_store_ps(wpos.local2[p].y, t[4]);
			_mm256_store_ps(wpos.local2[p].z, t[5]);
		}

		// Inverse inertia: diagonal * inertia scale and inertia rotation for dynamic bodies, zero otherwise
		{
			__m256 r[8];
			for (int i = 0; i < 8; ++i)
			{
				if (wide.write1 & (1u << i))
				{
					const MotionProperties *mp = wide.mp1[i];
					const Vec3 diag = mp->GetInverseInertiaDiagonal() * wide.invScale1[i];
					const Quat rot = mp->GetInertiaRotation();
					r[i] = _mm256_set_m128(rot.mValue.mValue, diag.mValue);
				}
				else
					r[i] = _mm256_setzero_ps();
			}
			__m256 t[8];
			sTranspose8(r, t);
			_mm256_store_ps(wpos.diag1.x, t[0]);
			_mm256_store_ps(wpos.diag1.y, t[1]);
			_mm256_store_ps(wpos.diag1.z, t[2]);
			_mm256_store_ps(wpos.rot1[0], t[4]);
			_mm256_store_ps(wpos.rot1[1], t[5]);
			_mm256_store_ps(wpos.rot1[2], t[6]);
			_mm256_store_ps(wpos.rot1[3], t[7]);
		}
		{
			__m256 r[8];
			for (int i = 0; i < 8; ++i)
			{
				if (wide.write2 & (1u << i))
				{
					const MotionProperties *mp = wide.mp2[i];
					const Vec3 diag = mp->GetInverseInertiaDiagonal() * wide.invScale2[i];
					const Quat rot = mp->GetInertiaRotation();
					r[i] = _mm256_set_m128(rot.mValue.mValue, diag.mValue);
				}
				else
					r[i] = _mm256_setzero_ps();
			}
			__m256 t[8];
			sTranspose8(r, t);
			_mm256_store_ps(wpos.diag2.x, t[0]);
			_mm256_store_ps(wpos.diag2.y, t[1]);
			_mm256_store_ps(wpos.diag2.z, t[2]);
			_mm256_store_ps(wpos.rot2[0], t[4]);
			_mm256_store_ps(wpos.rot2[1], t[5]);
			_mm256_store_ps(wpos.rot2[2], t[6]);
			_mm256_store_ps(wpos.rot2[3], t[7]);
		}
	}
}

namespace
{

static JPH_INLINE V3 sCross(const V3 &inA, const V3 &inB)
{
	return {
		_mm256_fnmadd_ps(inA.z, inB.y, _mm256_mul_ps(inA.y, inB.z)),
		_mm256_fnmadd_ps(inA.x, inB.z, _mm256_mul_ps(inA.z, inB.x)),
		_mm256_fnmadd_ps(inA.y, inB.x, _mm256_mul_ps(inA.x, inB.y))
	};
}

// Rotation matrix columns of a unit quaternion (per lane in x/y/z/w)
static JPH_INLINE void sQuatToColumns(const V3 &inXYZ, __m256 inW, V3 outColumns[3])
{
	const __m256 x = inXYZ.x;
	const __m256 y = inXYZ.y;
	const __m256 z = inXYZ.z;
	const __m256 two = _mm256_set1_ps(2.0f);
	const __m256 xx = _mm256_mul_ps(x, x);
	const __m256 yy = _mm256_mul_ps(y, y);
	const __m256 zz = _mm256_mul_ps(z, z);
	const __m256 xy = _mm256_mul_ps(x, y);
	const __m256 xz = _mm256_mul_ps(x, z);
	const __m256 yz = _mm256_mul_ps(y, z);
	const __m256 zw = _mm256_mul_ps(z, inW);
	const __m256 yw = _mm256_mul_ps(y, inW);
	const __m256 xw = _mm256_mul_ps(x, inW);
	const __m256 one = _mm256_set1_ps(1.0f);

	outColumns[0].x = _mm256_fnmadd_ps(two, _mm256_add_ps(yy, zz), one);
	outColumns[0].y = _mm256_mul_ps(two, _mm256_add_ps(xy, zw));
	outColumns[0].z = _mm256_mul_ps(two, _mm256_sub_ps(xz, yw));
	outColumns[1].x = _mm256_mul_ps(two, _mm256_sub_ps(xy, zw));
	outColumns[1].y = _mm256_fnmadd_ps(two, _mm256_add_ps(xx, zz), one);
	outColumns[1].z = _mm256_mul_ps(two, _mm256_add_ps(yz, xw));
	outColumns[2].x = _mm256_mul_ps(two, _mm256_add_ps(xz, yw));
	outColumns[2].y = _mm256_mul_ps(two, _mm256_sub_ps(yz, xw));
	outColumns[2].z = _mm256_fnmadd_ps(two, _mm256_add_ps(xx, yy), one);
}

// Quaternion product a * b, per lane
static JPH_INLINE void sQuatMul(const V3 &inAXYZ, __m256 inAW, __m256 inBX, __m256 inBY, __m256 inBZ, __m256 inBW, V3 &outXYZ, __m256 &outW)
{
	outW = _mm256_fnmadd_ps(inAXYZ.x, inBX, _mm256_fnmadd_ps(inAXYZ.y, inBY, _mm256_fnmadd_ps(inAXYZ.z, inBZ, _mm256_mul_ps(inAW, inBW))));
	outXYZ.x = _mm256_fmadd_ps(inAW, inBX, _mm256_fmadd_ps(inAXYZ.x, inBW, _mm256_fmsub_ps(inAXYZ.y, inBZ, _mm256_mul_ps(inAXYZ.z, inBY))));
	outXYZ.y = _mm256_fmadd_ps(inAW, inBY, _mm256_fmadd_ps(inAXYZ.y, inBW, _mm256_fmsub_ps(inAXYZ.z, inBX, _mm256_mul_ps(inAXYZ.x, inBZ))));
	outXYZ.z = _mm256_fmadd_ps(inAW, inBZ, _mm256_fmadd_ps(inAXYZ.z, inBW, _mm256_fmsub_ps(inAXYZ.x, inBY, _mm256_mul_ps(inAXYZ.y, inBX))));
}

// Multiply a vector by rotation columns: c0*x + c1*y + c2*z
static JPH_INLINE V3 sRotate(const V3 inColumns[3], __m256 inX, __m256 inY, __m256 inZ)
{
	return {
		_mm256_fmadd_ps(inColumns[0].x, inX, _mm256_fmadd_ps(inColumns[1].x, inY, _mm256_mul_ps(inColumns[2].x, inZ))),
		_mm256_fmadd_ps(inColumns[0].y, inX, _mm256_fmadd_ps(inColumns[1].y, inY, _mm256_mul_ps(inColumns[2].y, inZ))),
		_mm256_fmadd_ps(inColumns[0].z, inX, _mm256_fmadd_ps(inColumns[1].z, inY, _mm256_mul_ps(inColumns[2].z, inZ)))
	};
}

// Sum of very small rotations applied once. Lanes with a negligible step keep the old quaternion bit for bit.
static JPH_INLINE void sIntegrateRotation(const V3 &inOldXYZ, __m256 inOldW, const V3 &inStep, V3 &outXYZ, __m256 &outW)
{
	const __m256 t2 = sDot(inStep, inStep);
	// Half the angle's sine over the angle, and its cosine, as series: the steps are small
	const __m256 scale = _mm256_fmadd_ps(t2, _mm256_fmsub_ps(t2, _mm256_set1_ps(1.0f / 3840.0f), _mm256_set1_ps(1.0f / 48.0f)), _mm256_set1_ps(0.5f));
	const __m256 cos_part = _mm256_fmadd_ps(t2, _mm256_fmsub_ps(t2, _mm256_set1_ps(1.0f / 384.0f), _mm256_set1_ps(1.0f / 8.0f)), _mm256_set1_ps(1.0f));

	V3 dq;
	dq.x = _mm256_mul_ps(inStep.x, scale);
	dq.y = _mm256_mul_ps(inStep.y, scale);
	dq.z = _mm256_mul_ps(inStep.z, scale);
	const __m256 dqw = cos_part;

	V3 nq;
	__m256 nqw;
	sQuatMul(dq, dqw, inOldXYZ.x, inOldXYZ.y, inOldXYZ.z, inOldW, nq, nqw);

	const __m256 len_sq = _mm256_fmadd_ps(nq.x, nq.x, _mm256_fmadd_ps(nq.y, nq.y, _mm256_fmadd_ps(nq.z, nq.z, _mm256_mul_ps(nqw, nqw))));
	const __m256 inv_len = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(_mm256_max_ps(len_sq, _mm256_set1_ps(FLT_MIN))));

	const __m256 keep_old = _mm256_cmp_ps(t2, _mm256_set1_ps(1.0e-12f), _CMP_LE_OQ);
	outXYZ.x = _mm256_blendv_ps(_mm256_mul_ps(nq.x, inv_len), inOldXYZ.x, keep_old);
	outXYZ.y = _mm256_blendv_ps(_mm256_mul_ps(nq.y, inv_len), inOldXYZ.y, keep_old);
	outXYZ.z = _mm256_blendv_ps(_mm256_mul_ps(nq.z, inv_len), inOldXYZ.z, keep_old);
	outW = _mm256_blendv_ps(_mm256_mul_ps(nqw, inv_len), inOldW, keep_old);
}

static JPH_INLINE void sStoreBody(Body *const ioBody[8], uint32 inWriteMask, const V3 &inPosition, const V3 &inQuatXYZ, __m256 inQuatW)
{
	if (inWriteMask == 0)
		return;
	__m256 t[8] = { inPosition.x, inPosition.y, inPosition.z, inPosition.z, inQuatXYZ.x, inQuatXYZ.y, inQuatXYZ.z, inQuatW };
	__m256 r[8];
	sTranspose8(t, r);
	for (int i = 0; i < 8; ++i)
		if (inWriteMask & (1u << i))
			_mm256_storeu_ps(reinterpret_cast<float *>(ioBody[i]), r[i]);
}

} // anonymous namespace

void ContactConstraintManager::SolvePositionsWide(const uint32 *inBegin, const uint32 *inEnd, uint32 inBlock)
{
	const uint32 num_items = uint32(inEnd - inBegin);
	const uint32 num_blocks = (num_items + 7) / 8;
	const __m256 slop = _mm256_set1_ps(mPhysicsSettings.mPenetrationSlop);
	const __m256 max_pen = _mm256_set1_ps(-mPhysicsSettings.mMaxPenetrationDistance);
	const __m256 minus_baumgarte = _mm256_set1_ps(-mPhysicsSettings.mBaumgarte);
	const __m256 flt_min = _mm256_set1_ps(FLT_MIN);
	const __m256 zero = _mm256_setzero_ps();

	for (uint32 b = 0; b < num_blocks; ++b)
	{
		WidePositions &wpos = mWidePositions[inBlock + b];
		const uint32 *block_begin = inBegin + b * 8;
		const uint32 *block_end = block_begin + min<uint32>(8, num_items - b * 8);
		if (wpos.scalar)
		{
			SolvePositionConstraints(block_begin, block_end);
			continue;
		}

		if (b + 1 < num_blocks)
		{
			WidePositions &next_wpos = mWidePositions[inBlock + b + 1];
			for (int i = 0; i < 8; ++i)
			{
				PrefetchL1(next_wpos.body1[i]);
				PrefetchL1(next_wpos.body2[i]);
			}
		}

		// Body layout: position (x y z pad) then rotation (x y z w); read both with one load per body
		V3 pos1, rot1q, pos2, rot2q;
		__m256 rot1w, rot2w;
		{
			__m256 r[8];
			for (int i = 0; i < 8; ++i)
				r[i] = _mm256_loadu_ps(reinterpret_cast<const float *>(wpos.body1[i]));
			__m256 t[8];
			sTranspose8(r, t);
			pos1 = { t[0], t[1], t[2] };
			rot1q = { t[4], t[5], t[6] };
			rot1w = t[7];
		}
		{
			__m256 r[8];
			for (int i = 0; i < 8; ++i)
				r[i] = _mm256_loadu_ps(reinterpret_cast<const float *>(wpos.body2[i]));
			__m256 t[8];
			sTranspose8(r, t);
			pos2 = { t[0], t[1], t[2] };
			rot2q = { t[4], t[5], t[6] };
			rot2w = t[7];
		}
		const V3 delta = sSub(pos1, pos2);

		V3 col1[3], col2[3], acol1[3], acol2[3];
		sQuatToColumns(rot1q, rot1w, col1);
		sQuatToColumns(rot2q, rot2w, col2);
		V3 qiq1, qiq2;
		__m256 qiq1w, qiq2w;
		sQuatMul(rot1q, rot1w, _mm256_load_ps(wpos.rot1[0]), _mm256_load_ps(wpos.rot1[1]), _mm256_load_ps(wpos.rot1[2]), _mm256_load_ps(wpos.rot1[3]), qiq1, qiq1w);
		sQuatMul(rot2q, rot2w, _mm256_load_ps(wpos.rot2[0]), _mm256_load_ps(wpos.rot2[1]), _mm256_load_ps(wpos.rot2[2]), _mm256_load_ps(wpos.rot2[3]), qiq2, qiq2w);
		sQuatToColumns(qiq1, qiq1w, acol1);
		sQuatToColumns(qiq2, qiq2w, acol2);

		const WideContacts &wide = mWide[inBlock + b];
		const V3 n = { _mm256_load_ps(wide.n.x), _mm256_load_ps(wide.n.y), _mm256_load_ps(wide.n.z) };
		const __m256 invM1 = _mm256_load_ps(wide.invM1);
		const __m256 invM2 = _mm256_load_ps(wide.invM2);
		const V3 diag1 = { _mm256_load_ps(wpos.diag1.x), _mm256_load_ps(wpos.diag1.y), _mm256_load_ps(wpos.diag1.z) };
		const V3 diag2 = { _mm256_load_ps(wpos.diag2.x), _mm256_load_ps(wpos.diag2.y), _mm256_load_ps(wpos.diag2.z) };

		V3 dp1 = { zero, zero, zero };
		V3 dw1 = { zero, zero, zero };
		V3 dp2 = { zero, zero, zero };
		V3 dw2 = { zero, zero, zero };
		__m256 active_any = zero;

		// Rotations, delta and inertia are those at the start of the block for all its contact points
		for (uint32 p = 0; p < wpos.numPoints; ++p)
		{
			const V3 r1 = sRotate(col1, _mm256_load_ps(wpos.local1[p].x), _mm256_load_ps(wpos.local1[p].y), _mm256_load_ps(wpos.local1[p].z));
			const V3 r2 = sRotate(col2, _mm256_load_ps(wpos.local2[p].x), _mm256_load_ps(wpos.local2[p].y), _mm256_load_ps(wpos.local2[p].z));

			__m256 sep = sDot(n, sSub(sSub(r2, r1), delta));
			sep = _mm256_max_ps(_mm256_add_ps(sep, slop), max_pen);

			const V3 x1 = sCross(r1, n);
			const V3 x2 = sCross(r2, n);
			const __m256 b1x = sDot(acol1[0], x1);
			const __m256 b1y = sDot(acol1[1], x1);
			const __m256 b1z = sDot(acol1[2], x1);
			const __m256 b2x = sDot(acol2[0], x2);
			const __m256 b2y = sDot(acol2[1], x2);
			const __m256 b2z = sDot(acol2[2], x2);
			const __m256 db1x = _mm256_mul_ps(diag1.x, b1x);
			const __m256 db1y = _mm256_mul_ps(diag1.y, b1y);
			const __m256 db1z = _mm256_mul_ps(diag1.z, b1z);
			const __m256 db2x = _mm256_mul_ps(diag2.x, b2x);
			const __m256 db2y = _mm256_mul_ps(diag2.y, b2y);
			const __m256 db2z = _mm256_mul_ps(diag2.z, b2z);
			const V3 i1 = {
				_mm256_fmadd_ps(acol1[0].x, db1x, _mm256_fmadd_ps(acol1[1].x, db1y, _mm256_mul_ps(acol1[2].x, db1z))),
				_mm256_fmadd_ps(acol1[0].y, db1x, _mm256_fmadd_ps(acol1[1].y, db1y, _mm256_mul_ps(acol1[2].y, db1z))),
				_mm256_fmadd_ps(acol1[0].z, db1x, _mm256_fmadd_ps(acol1[1].z, db1y, _mm256_mul_ps(acol1[2].z, db1z)))
			};
			const V3 i2 = {
				_mm256_fmadd_ps(acol2[0].x, db2x, _mm256_fmadd_ps(acol2[1].x, db2y, _mm256_mul_ps(acol2[2].x, db2z))),
				_mm256_fmadd_ps(acol2[0].y, db2x, _mm256_fmadd_ps(acol2[1].y, db2y, _mm256_mul_ps(acol2[2].y, db2z))),
				_mm256_fmadd_ps(acol2[0].z, db2x, _mm256_fmadd_ps(acol2[1].z, db2y, _mm256_mul_ps(acol2[2].z, db2z)))
			};
			const __m256 k1 = _mm256_fmadd_ps(b1x, db1x, _mm256_fmadd_ps(b1y, db1y, _mm256_mul_ps(b1z, db1z)));
			const __m256 k2 = _mm256_fmadd_ps(b2x, db2x, _mm256_fmadd_ps(b2y, db2y, _mm256_mul_ps(b2z, db2z)));
			const __m256 K = _mm256_add_ps(_mm256_add_ps(invM1, invM2), _mm256_add_ps(k1, k2));

			__m256 mask = _mm256_cmp_ps(sep, zero, _CMP_LT_OQ);
			mask = _mm256_and_ps(mask, _mm256_cmp_ps(K, flt_min, _CMP_GE_OQ));
			mask = _mm256_and_ps(mask, _mm256_cmp_ps(_mm256_load_ps(wpos.used[p]), zero, _CMP_GT_OQ));
			active_any = _mm256_or_ps(active_any, mask);

			const __m256 lambda = _mm256_and_ps(_mm256_div_ps(_mm256_mul_ps(minus_baumgarte, sep), _mm256_max_ps(K, flt_min)), mask);
			const __m256 l1 = _mm256_mul_ps(lambda, invM1);
			const __m256 l2 = _mm256_mul_ps(lambda, invM2);
			dp1.x = _mm256_fnmadd_ps(l1, n.x, dp1.x);
			dp1.y = _mm256_fnmadd_ps(l1, n.y, dp1.y);
			dp1.z = _mm256_fnmadd_ps(l1, n.z, dp1.z);
			dw1.x = _mm256_fnmadd_ps(lambda, i1.x, dw1.x);
			dw1.y = _mm256_fnmadd_ps(lambda, i1.y, dw1.y);
			dw1.z = _mm256_fnmadd_ps(lambda, i1.z, dw1.z);
			dp2.x = _mm256_fmadd_ps(l2, n.x, dp2.x);
			dp2.y = _mm256_fmadd_ps(l2, n.y, dp2.y);
			dp2.z = _mm256_fmadd_ps(l2, n.z, dp2.z);
			dw2.x = _mm256_fmadd_ps(lambda, i2.x, dw2.x);
			dw2.y = _mm256_fmadd_ps(lambda, i2.y, dw2.y);
			dw2.z = _mm256_fmadd_ps(lambda, i2.z, dw2.z);
		}

		const bool any_active = _mm256_movemask_ps(active_any) != 0;
		if (!any_active)
			continue;

		V3 new_pos1 = { _mm256_add_ps(pos1.x, dp1.x), _mm256_add_ps(pos1.y, dp1.y), _mm256_add_ps(pos1.z, dp1.z) };
		V3 new_pos2 = { _mm256_add_ps(pos2.x, dp2.x), _mm256_add_ps(pos2.y, dp2.y), _mm256_add_ps(pos2.z, dp2.z) };
		V3 new_rot1, new_rot2;
		__m256 new_rot1w, new_rot2w;
		sIntegrateRotation(rot1q, rot1w, dw1, new_rot1, new_rot1w);
		sIntegrateRotation(rot2q, rot2w, dw2, new_rot2, new_rot2w);

		sStoreBody(wpos.body1, wpos.write1, new_pos1, new_rot1, new_rot1w);
		sStoreBody(wpos.body2, wpos.write2, new_pos2, new_rot2, new_rot2w);
	}
}
