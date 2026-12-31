# Technical Writeups

*Dear reader,*

Frankly, I started keeping these notes as a record of all the things I didn't understand, or at best the difference between my initial, self-flattering misapprehension and reality as ascertained by experiment. Once the code change is pulled in and there has been some discussion, possibly lengthy, as to why it's needed, all trace of the time I spent being confidently mistaken is erased. There's no need to point out that many people would appreciate a note with any old commits they dig up.

So if there's something of interest to you, you'll find it under the relevant subsystem directory. I don't want to group them in order of discovery; that would be arbitrary, and anyway I want to associate each note with the specific data and other information that led to a solution. So if you come across something similar, you may save yourself some fruitless speculation and at least one wasted evening.

I'm not great at being proactive, so I'm inclined to be suspicious of anything that "just works" and to apply some extra check, usually the most obvious but seemingly unnecessary one. It turns out this is invariably the test that fails if I don't get to bed soon. I find writing them up fairly quickly after an incident, while my memory is still fresh with all my errors and confusions, drastically cuts down the length. I'm quite happy about this, since I doubt that most of this introductory flab would help the reader understand the bug, and I'd prefer not to write a polished account of events if all it shows is that I can look dignified about admitting I was wrong.

There's nothing particularly philosophical about this series of posts; expect the older ones to look somewhat out of place compared to more recent additions. It's a good analogy for the piecemeal fashion in which I come to understand things, once I start examining the data. If there's anything wrong, an assumption I've failed to state, a simpler fix, and so on, I'd welcome an issue or comment. At least being stupid at the beginning hasn't kept me awake at night.

---

## Notes

- [GPU](gpu/README.md) — `cudnn-frontend`, `flashinfer`, `triton`, `cutlass`, `cccl`
- [Compilers](compilers/README.md) — `llvm-mlir`, `rust-cranelift`
- [Verification and ZK](verification-and-zk/README.md) — `llzk`, `leo`, `plonky3`, `z3`, `openvm`, `stellar`

---

Cyne ([`@1sgtpepper`](https://github.com/1sgtpepper))
