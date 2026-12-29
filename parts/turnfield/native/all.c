/* The turn solver, with its memory carrying on into files where there's a limit. */
#include "spill.h"
#undef OUT
#undef FAR /* Windows has its own FAR and tell */
#define tell turns_tell
#include "turns.c"

/* How many threads calls from this thread may use. */
SHARED void turns_threads(int many) { omp_set_num_threads(many); }
