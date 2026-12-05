# XPv4 ROCS

**Continuous Tanimoto (ROCS) over 1,048,576 3D conformers** via Dinkelbach
fractional programming and the XPv4 page hierarchy.

Each conformer is a 63D pharmacophore field lifted to
`K_t = [K_t[0..62], -||K_t||^2]`, and the parametric query is
`Q(tau) = [(1+tau) Q, tau]`. Then

`<Q(tau), K_t> > tau ||Q||^2  <=>  Tanimoto(Q, K_t) > tau`

so maximizing the ratio becomes a short sequence of exact linear XPv4 queries,
warm-started from the L3 top-8. The identity was checked numerically (exact to
1e-14 over random vectors).

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 conformers, B = 8 queries:

| metric | XPv4 | brute force FP32 |
|---|---:|---:|
| build | 317.33 ms | |
| query | **2.365 ms** min (191.4x) | 452.66 ms |
| chunks opened | 128 / 524,288 (0.0244%) | 100% |
| iterations | 1 (Dinkelbach) | |
| exact argmax | **8/8** | reference |
| Tanimoto[0] | 0.99985 | 0.99985 |

The author's 8-core run reported 205.0x and the same 0.0244% chunk fraction;
here it is 191.4x on 2 cores. After one Dinkelbach iteration the certified
optimum equals the brute-force optimum for all 8 queries.

## Honest limits

- The conformers are synthetic nonnegative feature vectors, not real molecules;
  this verifies the algorithm (exact fractional optimum), not a docking claim.
- The warm start scans all pages once, which is why the index build matters.
- One iteration suffices because the warm start is already near optimal; a
  harder query set could need more (the loop caps at 10).
- Timing is 2-core and data-dependent.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_rocs.c -o xp_rocs -lm
./xp_rocs
```

Exits 0 when all 8 Tanimoto optima match brute force (they do).

## License

MIT.
