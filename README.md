# Searching for short lattice vectors

[简体中文](README.zh-CN.md)

In my 2025 SURF project, I explored two ways to find shorter vectors in a lattice.

## [Double DQN · Choosing rows for lattice reduction](ddqn/README.md)

I trained a PyTorch agent to select either consecutive rows or vectors pointing in similar directions. On a 50-dimensional basis, the contiguous-block search reduced the length of the first vector by up to **32.95%** relative to the initial LLL reduction. The loss later diverged and the length returned to its starting value.

## [BGJ sieving · Finding pairs that yield shorter vectors](bgj/README.md)

I grouped vectors into buckets and tested whether their sum or difference was shorter. In four BGJ3 runs on random bases of 80 to 120 dimensions, the minimum length in the sample fell by **7.78% to 10.91%**.
