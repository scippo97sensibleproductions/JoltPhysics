# Jolt Physics for AxlePhysics

This is a fork of [Jolt Physics](https://github.com/jrouwe/JoltPhysics) by Jorrit Rouwe. [AxlePhysics](https://github.com/scippo97sensibleproductions/AxlePhysics) builds its native library from the branch `axle`.
`axle` is Jolt's `master` plus a few changes that make it faster for piles, walls, rays and sphere casts. Each change is a commit of its own:

    git log --no-merges upstream/master..axle

Bugs in anything else belong to Jolt itself. The changes need a CPU with AVX2 and single precision, and are tested on Windows x64 only.

## Updates

Every week `.github/workflows/axle-update.yml` merges Jolt's `master` into `axle`, up to the newest commit that merges, builds, passes the tests of AxlePhysics and is not slower.
AxlePhysics looks at `axle` every day, builds its library from a new commit, and releases it.

When a commit does not work, `axle` stops right before it and an issue names it. Then:

    git fetch upstream
    git checkout axle
    git merge <the commit in the issue>
    git push origin axle

and close the issue. The next run goes on from there.

`.github/workflows` holds only our own workflow. Jolt's would run on every push here, and GitHub does not let a workflow push changes to workflow files.
The weekly job leaves them out by itself; when you merge by hand, delete the ones git complains about: `git rm .github/workflows/<name>`.
