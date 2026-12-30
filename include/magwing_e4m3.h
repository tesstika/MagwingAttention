#ifndef MAGWING_E4M3_H
#define MAGWING_E4M3_H
#include "magwing_attn.h"
#define MW_E4M3 INT32_C(2)
#define MW_STATUS_INSUFFICIENT_WORKSPACE MW_WORKSPACE
/* Algorithm 2 uses the existing ABI. Supply at least the reported byte
   count, aligned to 256, disjoint from all tensors and other live calls. */
#endif
