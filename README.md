# CHALPX
CHALPX (Compiler-guided Heterogeneity-Aware Loop Parallelism on HPX) adapts HPX's parallel loops to the capacity each core actually delivers on shared big.LITTLE and x86 nodes: per-class splits, in-class stealing, sit-outs for preempted cores, caller migration. Includes a Clang plugin and NAS/PolyBench/LULESH ports.
