// Licensed under the MIT License.
//
// The simple random number generator shared by all languages. The 32-bit
// multiply wraps around, just as it does in the other implementations.

I64 rand_current = 1;

F64 SimpleRand()
{
  I64 p = 2147483647;
  rand_current = (rand_current * 16807 & 0xFFFFFFFF) % p;
  return rand_current(F64) / p(F64);
}
