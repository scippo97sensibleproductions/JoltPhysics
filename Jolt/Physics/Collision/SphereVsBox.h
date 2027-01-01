// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2021 Jorrit Rouwe
// SPDX-License-Identifier: MIT
// Added by AxlePhysics: a sphere against a box without GJK. Where a closed form is not enough, the general convex functions decide.

#pragma once

#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>

JPH_NAMESPACE_BEGIN

/// A box whose corners are rounded with its convex radius: an inner box plus that radius
struct RoundedBox
{
	JPH_INLINE			RoundedBox(const Shape *inBox, Vec3Arg inScale, bool inShrink)
	{
		const BoxShape *box = static_cast<const BoxShape *>(inBox);
		mRadius = inShrink? ScaleHelpers::ScaleConvexRadius(box->GetConvexRadius(), inScale) : 0.0f;
		mInner = inScale.Abs() * box->GetHalfExtent() - Vec3::sReplicate(mRadius);
	}

	JPH_INLINE Vec3		GetClosest(Vec3Arg inPoint) const		{ return Vec3::sMax(-mInner, Vec3::sMin(mInner, inPoint)); }

	Vec3				mInner;
	float				mRadius;
};

static void sCollideSphereVsBox(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, [[maybe_unused]] const ShapeFilter &inShapeFilter)
{
	RoundedBox box(inShape2, inScale2, true);
	float radius = abs(inScale1.GetX()) * static_cast<const SphereShape *>(inShape1)->GetRadius();

	// The center of the sphere and the closest point of the inner box, in the space of the box
	Vec3 center = inCenterOfMassTransform2.Multiply3x3Transposed(inCenterOfMassTransform1.GetTranslation() - inCenterOfMassTransform2.GetTranslation());
	Vec3 closest = box.GetClosest(center);
	Vec3 delta = closest - center;
	float distance_sq = delta.LengthSq();
	if (distance_sq > Square(radius + box.mRadius + inCollideShapeSettings.mMaxSeparationDistance))
		return;

	Vec3 axis, on_box;
	float penetration_depth;
	if (distance_sq >= 1.0e-10f)
	{
		float distance = sqrt(distance_sq);
		axis = delta / distance;
		on_box = closest - box.mRadius * axis;
		penetration_depth = radius + box.mRadius - distance;
	}
	else
	{
		// The center is inside: out through the nearest face
		Vec3 to_face = box.mInner + Vec3::sReplicate(box.mRadius) - center.Abs();
		int face = to_face.GetLowestComponentIndex();
		axis = Vec3::sZero();
		axis.SetComponent(face, center[face] < 0.0f? 1.0f : -1.0f);
		on_box = center - to_face[face] * axis;
		penetration_depth = radius + to_face[face];
	}
	if (-penetration_depth >= ioCollector.GetEarlyOutFraction())
		return;

	// To world space, the axis points from the sphere to the box
	Vec3 axis_world = inCenterOfMassTransform2.Multiply3x3(axis);
	Vec3 point1 = inCenterOfMassTransform1.GetTranslation() + radius * axis_world;
	Vec3 point2 = inCenterOfMassTransform2 * on_box;
	CollideShapeResult result(point1, point2, axis_world, penetration_depth, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), TransformedShape::sGetBodyID(ioCollector.GetContext()));

	// A sphere has no faces
	if (inCollideShapeSettings.mCollectFacesMode == ECollectFacesMode::CollectFaces)
		static_cast<const BoxShape *>(inShape2)->GetSupportingFace(SubShapeID(), axis, inScale2, inCenterOfMassTransform2, result.mShape2Face);

	ioCollector.AddHit(result);
}

static void sCastSphereVsBox(const ShapeCast &inShapeCast, const ShapeCastSettings &inShapeCastSettings, const Shape *inShape, Vec3Arg inScale, const ShapeFilter &inShapeFilter, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, CastShapeCollector &ioCollector)
{
	auto general = [&]() { ConvexShape::sCastConvexVsConvex(inShapeCast, inShapeCastSettings, inShape, inScale, inShapeFilter, inCenterOfMassTransform2, inSubShapeIDCreator1, inSubShapeIDCreator2, ioCollector); };

	RoundedBox box(inShape, inScale, inShapeCastSettings.mUseShrunkenShapeAndConvexRadius);
	float radius = abs(inShapeCast.mScale.GetX()) * static_cast<const SphereShape *>(inShapeCast.mShape)->GetRadius();
	float total = radius + box.mRadius;
	Vec3 start = inShapeCast.mCenterOfMassStart.GetTranslation();
	Vec3 direction = inShapeCast.mDirection;

	// An overlap at the start needs a depth, and the extra radius moves the contact point
	if (inShapeCastSettings.mExtraConvexRadius != 0.0f || (box.GetClosest(start) - start).LengthSq() <= Square(total + 1.0e-3f))
	{
		general();
		return;
	}

	// The center has to enter the box that is larger by the radius on all sides
	float enter = 0.0f, exit = ioCollector.GetEarlyOutFraction();
	for (int i = 0; i < 3; ++i)
	{
		float s = start[i], d = direction[i], extent = box.mInner[i] + total;
		if (abs(d) < 1.0e-12f)
		{
			if (abs(s) > extent)
				return;
			continue;
		}
		float inv = 1.0f / d, t1 = (-extent - s) * inv, t2 = (extent - s) * inv;
		enter = max(enter, min(t1, t2));
		exit = min(exit, max(t1, t2));
		if (enter > exit)
			return;
	}

	// Beyond the inner box along one axis it is a face, along two an edge, along three a corner
	Vec3 entry = start + enter * direction;
	int outside[3], num_outside = 0, inside = 0;
	for (int i = 0; i < 3; ++i)
		if (abs(entry[i]) > box.mInner[i])
			outside[num_outside++] = i;
		else
			inside = i;

	float fraction = enter;
	if (num_outside == 2)
	{
		// The cylinder around the edge
		int x = outside[0], y = outside[1];
		float ox = entry[x] - (entry[x] > 0.0f? box.mInner[x] : -box.mInner[x]);
		float oy = entry[y] - (entry[y] > 0.0f? box.mInner[y] : -box.mInner[y]);
		float dx = direction[x], dy = direction[y];
		float a = dx * dx + dy * dy, b = ox * dx + oy * dy, c = ox * ox + oy * oy - total * total;
		float discriminant = b * b - a * c;
		if (a < 1.0e-12f || c < 0.0f)
		{
			if (c >= 0.0f)
				return; // Parallel to the edge and next to it
			general(); // Along the edge and through its end
			return;
		}
		if (discriminant < 0.0f || b > 0.0f)
		{
			// Missed this edge. A path that stays between the ends of it meets nothing else before it is out again.
			if (abs(start[inside] + exit * direction[inside]) > box.mInner[inside])
				general();
			return;
		}
		fraction = enter + (-b - sqrt(discriminant)) / a;
		if (abs(start[inside] + fraction * direction[inside]) > box.mInner[inside])
		{
			general();
			return;
		}
	}
	else if (num_outside != 1)
	{
		general();
		return;
	}
	if (fraction >= ioCollector.GetEarlyOutFraction())
		return;

	// The normal points from the sphere to the box
	Vec3 center = start + fraction * direction;
	Vec3 closest = box.GetClosest(center);
	Vec3 normal = (closest - center).NormalizedOr(Vec3::sAxisY());
	Vec3 point = inCenterOfMassTransform2 * (closest - box.mRadius * normal);
	ShapeCastResult result(fraction, point, point, inCenterOfMassTransform2.Multiply3x3(normal), false, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), TransformedShape::sGetBodyID(ioCollector.GetContext()));
	if (inShapeCastSettings.mCollectFacesMode == ECollectFacesMode::CollectFaces)
		static_cast<const BoxShape *>(inShape)->GetSupportingFace(SubShapeID(), normal, inScale, inCenterOfMassTransform2, result.mShape2Face);
	ioCollector.AddHit(result);
}

JPH_NAMESPACE_END
