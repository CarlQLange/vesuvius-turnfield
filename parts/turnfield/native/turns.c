/* Whole-number turns at the least total price.

   Every step asks for x[q] - x[p] = k, and costs up for every turn over and down for every turn under. The dual is a flow: each step carries some
   f between -down and up, all of up where it's over and all of -down where it's under, and anything between where it's met. When what comes into
   every piece equals what goes out, no other x is cheaper (Ford and Fulkerson's primal-dual method for flows of least cost).

   So: give every step a flow that suits x, and see which pieces are left with some over or some short. Look outwards from those of one kind until
   places are met that would take it, along steps that can pass it, nearest first; a step that's s turns off is s away. Move the pieces passed by as
   much as makes the ways between them open, which keeps every flow right for its step, and pass on what can be passed. Repeat until nothing is left.

   Pieces that lie together should have numbers close together. The pieces are split in four again and again, and every part is settled with its edge held
   still, side by side with others, before the part round it. The parts depend on n alone, so the answer doesn't depend on the threads. */
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PUSH 4 /* how much work passing on may take between rankings, against what the search took */
#define BLOCK 16384 /* pieces that one thread passes on among by itself, in a large part */
#define FEW 30 /* with fewer left than this, one thread does it */

#define LEAF 2048 /* a part this small is settled at once */
#define FAR INT_MAX
#define NONE -1
#define OUT -2
#define WRONG -2 /* given back when the steps aren't as they should be */
/* How many shares to split a loop in. gcc's runtime hands out no tasks at all once more than 64 a thread would be waiting: the thread that asked does the
   whole loop alone, without a word. */
static int shares(int64_t size, int64_t least) { int64_t most = 15 * omp_get_num_threads(); return (int)(size / least < most ? size / least + 1 : most); }

#define EVERY 5 /* seconds between reports */

#define SMALLEST 20000 /* no smaller problem is made of one this small */
#define MOST (1 << 29) /* a price past this is as good as a wall */

typedef void (*Watch)(const int32_t *x, int64_t n, double done);
typedef struct { Watch watch; const int32_t *x; int64_t n; double told, from, to, most, enough; } Report; /* x: the turns of the whole problem; from, to: the share of the work now in hand */
typedef struct { int32_t to, k, give, take; uint32_t back; } Half; /* a step seen from one end: what this end could still give the other, or take from it */

typedef struct {
    int64_t n;
    int32_t *x, *dist;             /* turns, and how far the search has come */
    int32_t *rank;                 /* steps from a place that would take it; NONE until known, OUT if the search never got there */
    uint8_t *done, *listed;
    Half *half;
    int64_t *from;                 /* where each piece's halves begin */
    int64_t *extra;                /* what comes into a piece less what goes out */
    int32_t *least, *most;         /* the first and last piece each is joined to */
    int32_t *seen, *live, *next, *level, *size, *line; /* scratch, a part using its own stretch */
    int failed, warm;               /* warm: started from the flows of a smaller problem, so it's nearly settled */
    Report *report;
    int64_t m; const int32_t *p, *q, *k, *up, *down; /* the steps as they were given */
    int64_t settled, whole, first;  /* first: how many were left when the last, whole part began */
} Net;

typedef struct { int32_t *at; int64_t size, room; } Pile;
typedef struct { Pile *pile; int count; } Piles;

static int put(Piles *s, int64_t which, int32_t v) {
    if (which >= s->count) {
        int64_t more = which + 16;
        Pile *grown = more > 1 << 26 ? NULL : realloc(s->pile, more * sizeof(Pile));
        if (!grown) return -1;
        memset(grown + s->count, 0, (more - s->count) * sizeof(Pile));
        s->pile = grown, s->count = (int)more;
    }
    Pile *b = &s->pile[which];
    if (b->size == b->room) {
        int64_t room = b->room ? 2 * b->room : 64;
        int32_t *grown = realloc(b->at, room * sizeof(int32_t));
        if (!grown) return -1;
        b->at = grown, b->room = room;
    }
    b->at[b->size++] = v;
    return 0;
}

static inline int held(const Net *g, int32_t v, int32_t lo, int32_t hi) { return g->least[v] < lo || g->most[v] >= hi; }

/* Looks outwards from the pieces with some over (kind 1) or some short (kind -1) until enough places are met that would take it: pieces of the
   other kind, or held ones, which take anything. Gives how far it went. The pieces passed are in seen, and done is 2 for the places met. */
static int32_t look(Net *g, int32_t lo, int32_t hi, int64_t many, int kind, Piles *piles, int64_t *found, int64_t *volume) {
    int32_t *seen = g->seen + lo, *live = g->live + lo, *x = g->x, *dist = g->dist, *rank = g->rank;
    uint8_t *done = g->done;
    int64_t order = 0, looked = 0, hit_at = 0, hits = 0, starts = 0, reluctant = g->warm ? 30 : INT32_MAX;
    int edge = 0;
    for (int64_t i = 0; i < many; i++) if (kind * g->extra[live[i]] > 0) {
        dist[live[i]] = 0, starts++;
        if (put(piles, 0, live[i])) return -1;
    }
    int32_t last = 0;
    for (int32_t reach = 0; reach < piles->count; reach++) {
        if (piles->pile[reach].size) last = reach;
        for (int64_t j = 0; j < piles->pile[reach].size; j++) {
            int32_t u = piles->pile[reach].at[j], xu = x[u];
            if (dist[u] != reach || done[u]) continue;
            done[u] = 1, rank[u] = NONE, seen[order++] = u;
            int still = held(g, u, lo, hi);
            if (still || kind * g->extra[u] < 0) done[u] = 2, hit_at = hits++ ? hit_at : looked;
            if (still) { edge = 1; continue; }
            looked += g->from[u + 1] - g->from[u];
            for (const Half *h = g->half + g->from[u], *end = g->half + g->from[u + 1]; h < end; h++) {
                int32_t v = h->to;
                if (v < lo || v >= hi) continue;
                if (done[v]) continue;
                int32_t away = kind * (h->k + xu - x[v]);
                if (away < 0 || reach + away >= dist[v] || (!away && !(kind > 0 ? h->give : h->take))) continue;
                dist[v] = reach + away;
                if (put(piles, reach + away, v)) return -1;
            }
        }
        if (hits && (edge || hits >= 4 * starts || looked > 2000 + reluctant * hit_at)) { *found = order, *volume = looked; return reach; }
    }
    if (hits) { *found = order, *volume = looked; return last; }
    return -1; /* what's over and what's short come to the same in every joined-up part, so this can't be */
}

/* The same for a large part, with threads sharing each distance. How far to go is judged a distance at a time and seen is put in order of number, so
   the answer doesn't depend on the threads. */
static int32_t look_wide(Net *g, int32_t lo, int32_t hi, int64_t many, int kind, int64_t *found, int64_t *volume) {
    int32_t *seen = g->seen + lo, *live = g->live + lo, *x = g->x, *dist = g->dist, *rank = g->rank, last = 0;
    uint8_t *done = g->done;
    int threads = omp_get_num_threads();
    Piles *each = calloc(threads, sizeof(Piles));
    int64_t looked = 0, hit_at = 0, hits = 0, starts = 0, reluctant = g->warm ? 30 : INT32_MAX, count = 1;
    int edge = 0, bad = !each;
    if (!bad) for (int64_t i = 0; i < many; i++) if (kind * g->extra[live[i]] > 0) {
        dist[live[i]] = 0, starts++;
        bad |= put(&each[0], 0, live[i]);
    }
    for (int32_t reach = 0; reach < count && !bad; reach++) {
        int64_t before = looked, some = hits;
        for (int again = 1; again; ) { /* those at no distance from each other are met in rounds */
            int64_t size = 0, steps = 0, met = 0, edges = 0, fails = 0;
            for (int t = 0; t < threads; t++) if (reach < each[t].count) {
                Pile *b = &each[t].pile[reach];
                size += b->size;
            }
            if (!(again = size > 0)) break;
            last = reach;
            int32_t *now = malloc(size * 4);
            if (!now) { bad = 1; break; }
            size = 0;
            for (int t = 0; t < threads; t++) if (reach < each[t].count) {
                Pile *b = &each[t].pile[reach];
                if (b->size) memcpy(now + size, b->at, b->size * 4);
                size += b->size, b->size = 0;
            }
#pragma omp taskloop num_tasks(shares(size, 512)) if (size > 1024) reduction(+ : steps, met, edges, fails) default(shared)
            for (int64_t j = 0; j < size; j++) {
                int32_t u = now[j], xu = x[u];
                Piles *mine = &each[omp_get_thread_num()];
                uint8_t none = 0;
                if (dist[u] != reach || !__atomic_compare_exchange_n(&done[u], &none, 1, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) continue;
                rank[u] = NONE;
                int still = held(g, u, lo, hi);
                if (still || kind * g->extra[u] < 0) __atomic_store_n(&done[u], 2, __ATOMIC_RELAXED), met++;
                if (still) { edges++; continue; }
                steps += g->from[u + 1] - g->from[u];
                for (const Half *h = g->half + g->from[u], *end = g->half + g->from[u + 1]; h < end; h++) {
                    int32_t v = h->to;
                    if (v < lo || v >= hi) continue;
                    int32_t away = kind * (h->k + xu - x[v]), was = __atomic_load_n(&dist[v], __ATOMIC_RELAXED);
                    if (away < 0 || reach + away >= was || (!away && !(kind > 0 ? h->give : h->take))) continue;
                    while (reach + away < was && !__atomic_compare_exchange_n(&dist[v], &was, reach + away, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
                    if (reach + away < was) fails += put(mine, reach + away, v) != 0;
                }
            }
            free(now);
            looked += steps, hits += met, edge |= edges > 0, bad |= fails > 0;
        }
        for (int t = 0; t < threads; t++) if (each[t].count > count) count = each[t].count;
        if (hits && !some) hit_at = (before + looked) / 2;
        if (hits && (edge || hits >= 4 * starts || looked > 2000 + reluctant * hit_at)) break;
    }
    int64_t order = 0;
#pragma omp taskloop num_tasks(shares((hi - lo) / BLOCK, 1)) default(shared)
    for (int32_t b = 0; b < (hi - lo + BLOCK - 1) / BLOCK; b++) {
        int32_t begin = lo + b * BLOCK, end = begin + BLOCK < hi ? begin + BLOCK : hi, mine = 0;
        for (int32_t v = begin; v < end; v++) {
            if (done[v]) seen[begin - lo + mine++] = v;
            else dist[v] = FAR;
        }
        g->line[lo + b] = mine;
    }
    for (int32_t b = 0; b < (hi - lo + BLOCK - 1) / BLOCK; b++) {
        int32_t mine = g->line[lo + b];
        memmove(seen + order, seen + (int64_t)b * BLOCK, mine * 4);
        order += mine;
    }
    if (each) for (int t = 0; t < threads; t++) {
        for (int b = 0; b < each[t].count; b++) free(each[t].pile[b].at);
        free(each[t].pile);
    }
    free(each);
    *found = order, *volume = looked;
    return bad || !hits ? -1 : last;
}

/* Ranks the pieces passed by how many steps they are from a place that was met, until all of those with something to pass on have one. Gives
   the highest. A row at a time, so that threads may share it: which rank a piece gets doesn't depend on who gets there first. */
static int32_t ranked(Net *g, int32_t lo, int32_t hi, int64_t takers, int kind, int64_t many, int64_t *lined) {
    const int32_t *seen = g->seen + lo, *live = g->live + lo, *x = g->x;
    int32_t *line = g->line + lo, *rank = g->rank, row = 0;
    int64_t begin = 0, end = 0, waiting = 0, starts = 0, looked = 0, hit_at = 0;
#pragma omp taskloop num_tasks(shares(*lined, 8192)) if (*lined > 32768) default(shared)
    for (int64_t j = 0; j < *lined; j++) rank[line[j]] = NONE;
    for (int64_t j = 0; j < many; j++) starts += kind * g->extra[live[j]] > 0 && rank[live[j]] == NONE && !held(g, live[j], lo, hi);
    for (int64_t j = 0; j < takers; j++) if (kind * g->extra[seen[j]] < 0 || held(g, seen[j], lo, hi)) rank[seen[j]] = 0, line[end++] = seen[j];
    while (begin < end && waiting < starts && !(g->warm && waiting && looked > 5000 + 3 * hit_at)) {
        int64_t stop = end, met = 0, steps = 0;
        row++;
#pragma omp taskloop num_tasks(shares(stop - begin, 512)) if (stop - begin > 2048) reduction(+ : met, steps) default(shared)
        for (int64_t j = begin; j < stop; j++) {
            int32_t u = line[j], xu = x[u], found[64], some = 0;
            steps += g->from[u + 1] - g->from[u];
            for (const Half *h = g->half + g->from[u], *last = g->half + g->from[u + 1]; h < last; h++) {
                int32_t v = h->to, none = NONE;
                if (!(kind > 0 ? h->take : h->give) || v < lo || v >= hi) continue;
                if (__atomic_load_n(&rank[v], __ATOMIC_RELAXED) != NONE || x[v] - xu != h->k) continue;
                if (!__atomic_compare_exchange_n(&rank[v], &none, row, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) continue;
                found[some++] = v, met += kind * g->extra[v] > 0;
                if (some == 64) memcpy(line + __atomic_fetch_add(&end, some, __ATOMIC_RELAXED), found, some * 4), some = 0;
            }
            if (some) memcpy(line + __atomic_fetch_add(&end, some, __ATOMIC_RELAXED), found, some * 4);
        }
        looked += steps, waiting += met, begin = stop;
        if (met) hit_at = looked;
    }
    *lined = end;
    return waiting ? row : 0;
}

/* How high ranks may be raised: places get further away as the near ones fill up. */
static int32_t highest(int32_t top, int32_t size) { return 3 * (int64_t)top + 50 < size - 1 ? 3 * top + 50 : size - 1; }

/* Passes on what there is of a kind among the ranked pieces, always to one a rank lower, raising the rank of those that are stuck: push and
   relabel, highest first (Goldberg and Tarjan). Stops when it has looked a few times as much as the search did. */
static int64_t pass_on(Net *g, int32_t lo, int32_t hi, int64_t lined, int kind, int64_t many, int64_t volume, int32_t top) {
    const int32_t *x = g->x, *line = g->line + lo;
    int32_t *rank = g->rank, *next = g->next, *live = g->live + lo, *level = g->level + lo, *size = g->size + lo, cap = highest(top, hi - lo), most = cap, high = 0;
    int64_t *extra = g->extra, looked = 0;
    for (int64_t j = 0; j < lined; j++) size[rank[line[j]]]++;
    for (int64_t j = 0; j < many; j++) {
        int32_t v = live[j], r = rank[v];
        if (r >= 0 && kind * extra[v] > 0 && (r || !held(g, v, lo, hi))) next[v] = level[r], level[r] = v, high = r > high ? r : high;
    }
    while (high >= 0 && looked < PUSH * volume) {
        int32_t v = level[high], xv, r;
        if (v < 0) { high--; continue; }
        level[high] = next[v], xv = x[v], r = rank[v];
        int64_t have = kind * extra[v];
        while (have > 0 && r <= cap) {
            int32_t best = INT_MAX;
            looked += g->from[v + 1] - g->from[v];
            for (Half *h = g->half + g->from[v], *end = g->half + g->from[v + 1]; h < end && have; h++) {
                int32_t u = h->to, *room = kind > 0 ? &h->give : &h->take;
                if (!*room || u < lo || u >= hi) continue;
                int32_t ru = rank[u];
                if (ru < 0 || (ru != r - 1 && ru >= best) || x[u] - xv != h->k) continue;
                if (ru != r - 1) { best = ru < best ? ru : best; continue; }
                int32_t some = *room > have ? (int32_t)have : *room;
                Half *b = &g->half[h->back];
                h->give -= kind * some, h->take += kind * some, b->give += kind * some, b->take -= kind * some;
                have -= some, high = r - 1 > high ? r - 1 : high;
                if (!g->listed[u]) g->listed[u] = 1, live[many++] = u;
                int was = kind * extra[u] > 0;
                extra[u] += kind * some;
                if (!was && kind * extra[u] > 0 && (ru || !held(g, u, lo, hi))) next[u] = level[ru], level[ru] = u;
            }
            if (!have) break;
            if (!--size[r] || best >= cap) { r = cap + 1; break; } /* with nobody left at a rank, nothing above it can get down */
            size[r = best + 1]++;
        }
        extra[v] = kind * have, rank[v] = r;
    }
    for (int32_t r = 0; r <= most; r++) level[r] = -1, size[r] = 0;
    return many;
}

/* One block's own share of passing on, with the ranks of all the other blocks as they were. What could go to another block waits. */
static int64_t within(Net *g, int32_t lo, int32_t hi, int32_t from, int32_t to, int kind, int32_t cap, int32_t *waiting) {
    const int32_t *x = g->x;
    int32_t *rank = g->rank, *next = g->next, *level = g->level + lo, *was = g->size, high = -1;
    int64_t *extra = g->extra, looked = 0;
    *waiting = 0;
    for (int32_t v = lo; v < hi; v++) {
        int32_t r = rank[v];
        if (r >= 0 && r <= cap && kind * extra[v] > 0 && (r || !held(g, v, from, to))) next[v] = level[r], level[r] = v, high = r > high ? r : high;
    }
    while (high >= 0) {
        int32_t v = level[high], xv, r;
        if (v < 0) { high--; continue; }
        level[high] = next[v], xv = x[v], r = rank[v];
        int64_t have = kind * extra[v];
        while (have > 0 && r <= cap) {
            int32_t best = INT_MAX;
            int crosses = 0;
            looked += g->from[v + 1] - g->from[v];
            for (Half *h = g->half + g->from[v], *end = g->half + g->from[v + 1]; h < end && have; h++) {
                int32_t u = h->to, *room = kind > 0 ? &h->give : &h->take;
                if (!*room) continue;
                int inside = u >= lo && u < hi;
                int32_t ru = was[u];
                if (ru < 0) continue;
                if (inside) ru = rank[u];
                if ((ru != r - 1 && ru >= best) || x[u] - xv != h->k) continue;
                if (ru != r - 1) { best = ru < best ? ru : best; continue; }
                if (!inside) { crosses = 1; continue; }
                int32_t some = *room > have ? (int32_t)have : *room;
                Half *b = &g->half[h->back];
                h->give -= kind * some, h->take += kind * some, b->give += kind * some, b->take -= kind * some;
                have -= some, high = r - 1 > high ? r - 1 : high;
                int had = kind * extra[u] > 0;
                extra[u] += kind * some;
                if (!had && kind * extra[u] > 0 && (ru || !held(g, u, from, to))) next[u] = level[ru], level[ru] = u;
            }
            if (!have) break;
            if (crosses) { g->live[lo + (*waiting)++] = v; break; }
            r = best >= cap ? cap + 1 : best + 1;
        }
        extra[v] = kind * have, rank[v] = r;
    }
    return looked;
}

/* The same as pass_on for a large part: block by block, side by side, then across between the blocks, over and over. Only blocks where something
   changed are looked at again. */
static int64_t pass_on_wide(Net *g, int32_t lo, int32_t hi, int kind, int64_t volume, int32_t top, int64_t *many) {
    const int32_t *x = g->x;
    int32_t *rank = g->rank, *was = g->size, cap = highest(top, BLOCK), blocks = (hi - lo) / BLOCK, wide = cap + 2;
    int32_t *waiting = malloc(blocks * sizeof(int32_t)), *left = calloc(blocks, sizeof(int32_t)), *held_at = calloc((size_t)blocks * wide, sizeof(int32_t)); /* held_at: how many pieces a block has at each rank */
    uint8_t *changed = malloc(blocks);
    int64_t *extra = g->extra, looked = 0, *count = calloc(wide, sizeof(int64_t));
    if (!waiting || !left || !held_at || !changed || !count) { free(waiting), free(left), free(held_at), free(changed), free(count); return -1; }
    #define BLOCK_OF(v) ((v) - lo < (int64_t)blocks * BLOCK ? ((v) - lo) / BLOCK : blocks - 1)
    memset(changed, 1, blocks);
    while (looked < PUSH * volume) {
        int64_t all = 0, steps = 0;
#pragma omp taskloop num_tasks(shares(blocks, 4)) reduction(+ : steps) default(shared)
        for (int32_t b = 0; b < blocks; b++) if (changed[b]) {
            int32_t begin = lo + b * BLOCK, end = b < blocks - 1 ? begin + BLOCK : hi, *at = held_at + (size_t)b * wide, some = 0;
            for (int32_t r = 0; r < wide; r++) if (at[r]) __atomic_fetch_sub(&count[r], at[r], __ATOMIC_RELAXED), at[r] = 0;
            for (int32_t v = begin; v < end; v++) {
                int32_t r = was[v] = rank[v];
                if (r < 0 || r > cap) continue;
                at[r]++;
                some += kind * extra[v] > 0 && (r || !held(g, v, lo, hi));
            }
            for (int32_t r = 0; r < wide; r++) if (at[r]) __atomic_fetch_add(&count[r], at[r], __ATOMIC_RELAXED);
            left[b] = some, changed[b] = 0, steps += end - begin;
        }
        int32_t empty = 0;
        while (empty <= cap && count[empty]) empty++; /* nothing above an empty rank can get down */
        int32_t above = empty;
        while (above <= cap && !count[above]) above++;
        if (above <= cap) {
#pragma omp taskloop num_tasks(shares(blocks, 4)) default(shared)
            for (int32_t b = 0; b < blocks; b++) {
                int32_t begin = lo + b * BLOCK, end = b < blocks - 1 ? begin + BLOCK : hi, *at = held_at + (size_t)b * wide, r = above, some = 0;
                while (r <= cap && !at[r]) r++;
                if (r > cap) continue;
                for (; r <= cap; r++) if (at[r]) __atomic_fetch_sub(&count[r], at[r], __ATOMIC_RELAXED), at[r] = 0;
                for (int32_t v = begin; v < end; v++) {
                    if (rank[v] > empty) rank[v] = was[v] = cap + 1;
                    some += rank[v] >= 0 && rank[v] <= cap && kind * extra[v] > 0 && (rank[v] || !held(g, v, lo, hi));
                }
                left[b] = some;
            }
        }
        for (int32_t b = 0; b < blocks; b++) all += left[b];
        if (all < FEW) break;
#pragma omp taskloop num_tasks(shares(blocks, 1)) reduction(+ : steps) default(shared)
        for (int32_t b = 0; b < blocks; b++) {
            int32_t begin = lo + b * BLOCK;
            waiting[b] = 0;
            if (left[b]) steps += within(g, begin, b < blocks - 1 ? begin + BLOCK : hi, lo, hi, kind, cap, &waiting[b]), changed[b] = 1;
        }
        looked += steps;
        /* What each has to pass on is noted first, so it doesn't matter who goes before whom. Nobody else touches a step while it's used: it only goes down. */
#pragma omp taskloop num_tasks(shares(blocks, 4)) default(shared)
        for (int32_t b = 0; b < blocks; b++) for (int32_t i = 0; i < waiting[b]; i++) {
            int32_t v = g->live[lo + b * BLOCK + i];
            g->next[v] = kind * extra[v] < INT32_MAX ? (int32_t)(kind * extra[v]) : INT32_MAX;
        }
#pragma omp taskloop num_tasks(shares(blocks, 4)) default(shared)
        for (int32_t b = 0; b < blocks; b++) for (int32_t i = 0; i < waiting[b]; i++) {
            int32_t v = g->live[lo + b * BLOCK + i], have = g->next[v];
            for (Half *h = g->half + g->from[v], *end = g->half + g->from[v + 1]; h < end && have; h++) {
                int32_t u = h->to, *room = kind > 0 ? &h->give : &h->take;
                if (u < lo || u >= hi || rank[u] != rank[v] - 1 || x[u] - x[v] != h->k || !*room) continue;
                int32_t some = *room > have ? have : *room;
                Half *b = &g->half[h->back];
                h->give -= kind * some, h->take += kind * some, b->give += kind * some, b->take -= kind * some;
                have -= some;
                __atomic_fetch_add(&extra[u], (int64_t)kind * some, __ATOMIC_RELAXED);
                __atomic_store_n(&changed[BLOCK_OF(u)], 1, __ATOMIC_RELAXED);
            }
            __atomic_fetch_sub(&extra[v], (int64_t)kind * (g->next[v] - have), __ATOMIC_RELAXED);
        }
    }
    free(left), free(held_at), free(changed);
    free(count);
    *many = 0;
#pragma omp taskloop num_tasks(shares(blocks, 4)) default(shared)
    for (int32_t b = 0; b < blocks; b++) {
        int32_t begin = lo + b * BLOCK, end = b < blocks - 1 ? begin + BLOCK : hi, mine = 0;
        for (int32_t v = begin; v < end; v++) {
            was[v] = 0;
            if ((g->listed[v] = extra[v] != 0)) g->live[begin + mine++] = v;
        }
        waiting[b] = mine;
    }
    for (int32_t b = 0; b < blocks; b++) {
        memmove(g->live + lo + *many, g->live + lo + (int64_t)b * BLOCK, waiting[b] * 4);
        *many += waiting[b];
    }
    free(waiting);
    return looked;
}

/* What's left falls about as evenly by its number of digits as anything does, so that's the measure once the parts are done. */
static void tell(Net *g, int64_t part, int64_t left) {
    Report *r = g->report;
    if (!r->watch) return;
#pragma omp critical(turns_watch)
    {
        g->settled += part;
        double parts = g->warm ? 0 : .5 * g->settled / g->whole, share = parts, now = omp_get_wtime();
        if (left >= 0) {
            if (!g->first) g->first = left + 2;
            double gone = 1 - log(left + 1.) / log(g->first);
            share = parts + (1 - parts) * (gone > 0 ? gone : 0);
        }
        double done = r->from + (r->to - r->from) * share;
        if (done > r->most) r->most = done;
        if (now - r->told > EVERY) r->watch(r->x, r->n, r->most), r->told = omp_get_wtime();
    }
}

/* Whether what's left is worth no more than a share `enough` of the price. The next move saves what's over times how far it goes, and those after
   it have always saved less between them. That's a guide from trying it, not a proof. */
static int near_enough(const Net *g, const int32_t *live, int64_t many, int kind, int32_t reach) {
    if (!g->report->enough || g->n != g->report->n) return 0;
    double over = 0, sum = 0;
    for (int64_t i = 0; i < many; i++) over += kind * g->extra[live[i]] > 0 ? kind * g->extra[live[i]] : 0;
#pragma omp taskloop num_tasks(shares(g->m, 100000)) reduction(+ : sum) default(shared)
    for (int64_t i = 0; i < g->m; i++) { int64_t s = (int64_t)g->x[g->q[i]] - g->x[g->p[i]] - g->k[i]; sum += (double)(s > 0 ? s * g->up[i] : -s * g->down[i]); }
    return over * (reach ? reach : 1) <= g->report->enough * sum;
}

/* Settles the pieces lo to hi. `many` of them, listed in live from lo, may have some over or some short. */
static int settle(Net *g, int32_t lo, int32_t hi, int64_t many, Piles *piles) {
    int32_t *seen = g->seen + lo, *live = g->live + lo, *x = g->x, *dist = g->dist;
    uint8_t *listed = g->listed, *done = g->done;
    while (1) {
        int64_t over = 0, kept = 0, found, volume;
        for (int64_t i = 0; i < many; i++) {
            int32_t v = live[i];
            listed[v] = g->extra[v] && !held(g, v, lo, hi);
            if (listed[v]) over += g->extra[v] > 0, live[kept++] = v;
        }
        many = kept;
        if (!many) return 0;
        int kind = over == many || (over && 2 * over <= many) ? 1 : -1; /* the rarer */
        int32_t reach = hi - lo > 8 * BLOCK ? look_wide(g, lo, hi, many, kind, &found, &volume) : look(g, lo, hi, many, kind, piles, &found, &volume);
        if (reach < 0) return -1;
        if (hi - lo == g->n && near_enough(g, live, many, kind, reach)) return 0;
        if (reach) for (int64_t j = 0; j < found; j++) x[seen[j]] -= kind * (reach - dist[seen[j]]);
        int64_t takers = 0, lined = 0;
        for (int64_t j = 0; j < found; j++) if (done[seen[j]] == 2) {
            int32_t v = seen[j];
            seen[j] = seen[takers], seen[takers++] = v;
        }
        while (1) {
            int32_t top = ranked(g, lo, hi, takers, kind, many, &lined);
            if (hi - lo == g->n) tell(g, 0, many);
            if (!top) break;
            if (hi - lo > 8 * BLOCK && top < BLOCK) {
                int64_t looked = pass_on_wide(g, lo, hi, kind, volume, top, &many);
                if (looked < 0) return -1;
                if (looked < PUSH * volume) many = pass_on(g, lo, hi, lined, kind, many, volume, top);
            } else many = pass_on(g, lo, hi, lined, kind, many, volume, top);
        }
        if (hi - lo > 8 * BLOCK) for (int64_t j = 0; j < found; j++) dist[seen[j]] = FAR, g->rank[seen[j]] = OUT, done[seen[j]] = 0;
        for (int b = 0; b < piles->count; b++) {
            for (int64_t j = 0; j < piles->pile[b].size; j++) {
                int32_t v = piles->pile[b].at[j];
                dist[v] = FAR, g->rank[v] = OUT, done[v] = 0;
            }
            piles->pile[b].size = 0;
        }
    }
}

/* Settles ever larger parts. What the edge of one was given waits for the part round it. */
static void part(Net *g, int32_t lo, int32_t hi) {
    if (g->failed) return;
    if (hi - lo > LEAF && !g->warm) {
        int64_t size = hi - lo;
        for (int32_t i = 0; i < 4; i++) {
#pragma omp task
            part(g, lo + (int32_t)(size * i / 4), lo + (int32_t)(size * (i + 1) / 4));
        }
#pragma omp taskwait
        if (g->failed) return;
    }
    int64_t many = 0;
    Piles piles = {0};
    for (int32_t v = lo; v < hi; v++) if (g->extra[v]) g->live[lo + many++] = v;
    if (settle(g, lo, hi, many, &piles)) g->failed = 1;
    for (int b = 0; b < piles.count; b++) free(piles.pile[b].at);
    free(piles.pile);
    tell(g, hi - lo, -1);
}

/* Settles the lot from x and flow, which become the answer. */
static int64_t solve(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, int32_t *flow, int warm, Report *report) {
    if (!n || !m) return 0;
    if (n < 0 || n >= INT32_MAX / 2 || m < 0 || 2 * m >= UINT32_MAX) return -1;
    Net g = {.n = n, .x = x, .report = report, .m = m, .p = p, .q = q, .k = k, .up = up, .down = down, .warm = warm};
    for (int64_t size = n; ; size = (size + 3) / 4) { g.whole += n; if (size <= LEAF) break; }
    int32_t **each[] = {&g.least, &g.most, &g.seen, &g.live, &g.next, &g.level, &g.size, &g.dist, &g.rank, &g.line};
    int bad = !(g.done = calloc(n, 1)) | !(g.listed = calloc(n, 1)) | !(g.half = malloc(2 * m * sizeof(Half))) | !(g.from = calloc(n + 2, 8)) | !(g.extra = calloc(n, 8));
    for (int i = 0; i < 10; i++) bad |= !(*each[i] = malloc(n * 4));
    if (!bad) {
        for (int64_t v = 0; v < n; v++) {
            g.dist[v] = FAR, g.rank[v] = OUT;
            g.least[v] = g.most[v] = (int32_t)v, g.level[v] = -1, g.size[v] = 0;
        }
        for (int64_t i = 0; i < m; i++) g.from[p[i] + 2]++, g.from[q[i] + 2]++;
        for (int64_t v = 0; v < n; v++) g.from[v + 2] += g.from[v + 1];
        for (int64_t i = 0; i < m; i++) {
            int64_t a = g.from[p[i] + 1]++, b = g.from[q[i] + 1]++;
            int32_t s = x[q[i]] - x[p[i]] - k[i], f = s > 0 ? up[i] : s < 0 ? -down[i] : flow[i];
            g.half[a] = (Half){q[i], k[i], up[i] - f, f + down[i], (uint32_t)b};
            g.half[b] = (Half){p[i], -k[i], f + down[i], up[i] - f, (uint32_t)a};
            g.extra[q[i]] += f, g.extra[p[i]] -= f;
            if (p[i] < g.least[q[i]]) g.least[q[i]] = p[i];
            if (q[i] > g.most[p[i]]) g.most[p[i]] = q[i];
        }
#pragma omp parallel if (n > 4 * LEAF)
#pragma omp single
        part(&g, 0, (int32_t)n);
    }
    if (!bad && !g.failed) for (int64_t v = 0, i = 0; v < n; v++) for (int64_t a = g.from[v]; a < g.from[v + 1]; a++) if (g.half[a].to > v) flow[i] = g.half[a].take - down[i], i++;
    free(g.done), free(g.listed), free(g.half), free(g.from), free(g.extra);
    for (int i = 0; i < 10; i++) free(*each[i]);
    return bad || g.failed ? -1 : 0;
}

/* A ladder of ever smaller problems comes first. Every piece is tied to the neighbour it holds to most firmly, pieces tied together
   move as one, and the smaller problem that leaves is settled first, the same way. Its turns and its flows come back down as the start for the larger
   one: what has to pass from one side of a scroll to the other is already on its way, and only what's uneven inside each group is left.
   Nothing here can spoil the answer. It's only a start, and the last solve is of every step. (As in multigrid; the ties are Boruvka's.) */
typedef struct { int32_t q, k, step; } Key;
static int by_key(const void *a, const void *b) {
    const Key *s = a, *t = b;
    return s->q != t->q ? (s->q > t->q) - (s->q < t->q) : s->k != t->k ? (s->k > t->k) - (s->k < t->k) : (s->step > t->step) - (s->step < t->step);
}

/* Ties each piece to the neighbour it holds to most firmly and moves it to where that tie is met. All that two pieces ask of each other counts
   together, so how firm a tie is says what the first turn away from their best would cost. With only_met, only ties that x meets already count. tie is the step that does it, or -1 at the head of a
   group, and group the number of the group each is in. Gives how many there are. */
static int64_t tied(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, int only_met, int32_t *tie, int32_t *group) {
    int64_t *firmest = malloc(n * 8), many = 0;
    int32_t *head = malloc(n * 4), *way = malloc(n * 4);
    if (!firmest || !head || !way) { free(firmest), free(head), free(way); return -1; }
    for (int64_t v = 0; v < n; v++) tie[v] = head[v] = -1, firmest[v] = -1;
    for (int64_t i = 0, end; i < m; i = end) {
        int64_t rise = 0, best = i, firm;
        for (end = i; end < m && p[end] == p[i] && q[end] == q[i] && (end == i || k[end] >= k[end - 1]); end++) rise -= down[end];
        while (rise + up[best] + down[best] < 0) rise += up[best] + (int64_t)down[best], best++;
        firm = rise + up[best] + down[best] < -rise ? rise + up[best] + down[best] : -rise;
        if (only_met && x[q[i]] - x[p[i]] != k[best]) continue;
        if (firm >= firmest[p[i]]) firmest[p[i]] = firm, tie[p[i]] = (int32_t)best;
        if (firm >= firmest[q[i]]) firmest[q[i]] = firm, tie[q[i]] = (int32_t)best;
    }
    #define OTHER(i, v) (p[i] == (v) ? q[i] : p[i])
    for (int64_t v = 0; v < n; v++) if (tie[v] >= 0) { /* two that chose each other: the lower one is the head */
        int32_t u = OTHER(tie[v], v);
        if (v < u && tie[u] == tie[v]) tie[v] = -1;
    }
    for (int64_t v = 0; v < n; v++) {
        int32_t u = (int32_t)v, depth = 0;
        for (; head[u] < 0 && tie[u] >= 0; u = OTHER(tie[u], u)) way[depth++] = u;
        if (head[u] < 0) head[u] = u;
        while (depth--) {
            int32_t w = way[depth], i = tie[w];
            x[w] = q[i] == w ? x[u] + k[i] : x[u] - k[i], head[w] = head[u], u = w;
        }
    }
    for (int64_t v = 0; v < n; v++) group[v] = -1;
    for (int64_t v = 0; v < n; v++) { int32_t h = head[v]; if (group[h] < 0) group[h] = (int32_t)many++; } /* numbered as they come, so neighbours stay close */
    for (int64_t v = 0; v < n; v++) head[v] = group[head[v]];
    memcpy(group, head, n * 4);
    free(firmest), free(head), free(way);
    return many;
}

/* Sends what's uneven along the ties, from the ends of each group to its head. */
static int even_out(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *up, const int32_t *down, const int32_t *tie, int32_t *flow) {
    int64_t *extra = calloc(n, 8), ready = 0;
    int32_t *kids = calloc(n, 4), *line = malloc(n * 4);
    if (extra && kids && line) {
        for (int64_t i = 0; i < m; i++) extra[q[i]] += flow[i], extra[p[i]] -= flow[i];
        for (int64_t v = 0; v < n; v++) if (tie[v] >= 0) kids[OTHER(tie[v], v)]++;
        for (int64_t v = 0; v < n; v++) if (!kids[v]) line[ready++] = (int32_t)v;
        for (int64_t j = 0; j < ready; j++) {
            int32_t v = line[j], i = tie[v];
            if (i < 0) continue;
            int32_t u = OTHER(i, v), way = q[i] == v ? -1 : 1;
            int64_t more = way * extra[v];
            if (more > up[i] - flow[i]) more = up[i] - flow[i];
            if (more < -down[i] - flow[i]) more = -down[i] - flow[i];
            flow[i] += (int32_t)more, extra[v] -= way * more, extra[u] += way * more;
            if (!--kids[u]) line[ready++] = u;
        }
    }
    int bad = !extra || !kids || !line;
    free(extra), free(kids), free(line);
    return bad ? -1 : 0;
}

static double price(int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, const int32_t *x) {
    int64_t sum = 0;
#pragma omp parallel for reduction(+ : sum)
    for (int64_t i = 0; i < m; i++) { int64_t s = (int64_t)x[q[i]] - x[p[i]] - k[i]; sum += s > 0 ? s * up[i] : -s * down[i]; }
    return (double)sum;
}

static int64_t ladder(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, int32_t *flow, int top, Report *report) {
    int64_t N = n, M = 0, bad = 0;
    int32_t *tie = malloc(n * 4), *group = malloc(n * 4), *into = NULL, *small[7] = {0}; /* small: p, q, k, up, down, x, flow */
    if (!tie || !group) bad = -1;
    if (!bad && n > SMALLEST) { /* from the start as given if that's cheaper than what the firmest ties make */
        int32_t *given = malloc(n * 4);
        if (given) {
            memcpy(given, x, n * 4);
            N = tied(n, m, p, q, k, up, down, x, 0, tie, group);
            if (N >= 0 && top && price(m, p, q, k, up, down, given) < price(m, p, q, k, up, down, x)) memcpy(x, given, n * 4), N = tied(n, m, p, q, k, up, down, x, 1, tie, group);
        }
        bad = !given || N < 0 ? -1 : 0;
        free(given);
    }
    int climbs = !bad && N < n * 4 / 5;
    if (climbs) {
        int64_t *from = calloc(N + 2, 8);
        Key *key = NULL;
        #define ENDS int32_t a = group[p[i]], b = group[q[i]], turned = a > b, s = x[q[i]] - x[p[i]] - k[i]; if (turned) { int32_t c = a; a = b, b = c; }
        if (from) {
            for (int64_t i = 0; i < m; i++) { ENDS; (void)s; if (a != b) from[a + 2]++, M++; }
            for (int64_t v = 0; v < N; v++) from[v + 2] += from[v + 1];
        }
        key = malloc((M + 1) * sizeof(Key)), into = malloc(m * 4);
        if (!from || !key || !into) bad = -1;
        else {
            for (int64_t i = 0; i < m; i++) { ENDS; into[i] = -1; if (a != b) key[from[a + 1]++] = (Key){b, turned ? s : -s, (int32_t)i}; }
#pragma omp parallel for schedule(dynamic, 1024)
            for (int64_t v = 0; v < N; v++) qsort(key + from[v], from[v + 1] - from[v], sizeof(Key), by_key);
            int64_t kept = 0;
            for (int64_t v = 0; v < N; v++) for (int64_t j = from[v]; j < from[v + 1]; j++) into[key[j].step] = (int32_t)(j > from[v] && key[j].q == key[j - 1].q && key[j].k == key[j - 1].k ? kept - 1 : kept++);
            for (int i = 0; i < 7; i++) if (!(small[i] = calloc((i == 5 ? N : kept) + 1, 4))) bad = -1;
            if (!bad) for (int64_t v = 0; v < N; v++) for (int64_t j = from[v]; j < from[v + 1]; j++) {
                int32_t i = key[j].step, c = into[i], turned = group[p[i]] > group[q[i]];
                int64_t above = small[3][c] + (int64_t)(turned ? down : up)[i], below = small[4][c] + (int64_t)(turned ? up : down)[i];
                small[0][c] = (int32_t)v, small[1][c] = key[j].q, small[2][c] = key[j].k;
                small[3][c] = above < MOST ? above : MOST, small[4][c] = below < MOST ? below : MOST;
            }
            M = kept;
        }
        free(from), free(key);
        double begin = report->from, end = report->to;
        report->to = begin + (end - begin) * M / (M + m);
        if (!bad) bad = ladder(N, M, small[0], small[1], small[2], small[3], small[4], small[5], small[6], 0, report);
        report->from = report->to, report->to = end;
        if (!bad) {
#pragma omp parallel for
            for (int64_t i = 0; i < m; i++) {
                ENDS;
                int32_t c = into[i];
                if (c < 0) { flow[i] = s > 0 ? up[i] : s < 0 ? -down[i] : 0; continue; }
                (void)a, (void)b;
                double room = (double)small[3][c] + small[4][c], share = room ? (small[6][c] + (double)small[4][c]) / room : 0; /* of the way from all below to all above */
                if (turned) share = 1 - share;
                flow[i] = (int32_t)(share * ((double)up[i] + down[i]) + .5) - down[i];
            }
#pragma omp parallel for
            for (int64_t v = 0; v < n; v++) x[v] += small[5][group[v]];
#pragma omp parallel for
            for (int64_t i = 0; i < m; i++) { int32_t s = x[q[i]] - x[p[i]] - k[i]; if (s) flow[i] = s > 0 ? up[i] : -down[i]; }
            bad = even_out(n, m, p, q, up, down, tie, flow);
        }
        for (int i = 0; i < 7; i++) free(small[i]);
        free(into);
    }
    free(tie), free(group);
    if (bad) return -1;
    return solve(n, m, p, q, k, up, down, x, flow, climbs, report);
}

/* Whether every step goes from a lower piece to a higher one, both of them there, in order of p. Others would spoil the flows without a word. */
static int in_order(int64_t n, int64_t m, const int32_t *p, const int32_t *q) {
    int64_t wrong = 0;
#pragma omp parallel for reduction(+ : wrong)
    for (int64_t i = 0; i < m; i++) wrong += p[i] < 0 || p[i] >= q[i] || q[i] >= n || (i && p[i] < p[i - 1]);
    return !wrong;
}

static int64_t turns(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, int32_t *flow, double enough, Watch watch) {
    if (!in_order(n, m, p, q)) return WRONG;
    memset(flow, 0, m * 4);
    Report report = {.watch = watch, .x = x, .n = n, .told = omp_get_wtime(), .to = 1, .enough = enough};
    return ladder(n, m, p, q, k, up, down, x, flow, 1, &report);
}

/* p < q, sorted by p. x is the start and becomes the answer, and flow says what every step carries at the end, for a solver that takes changes from
   there. -2 if a step joins a piece to itself, goes from a higher piece to a lower or
   to none, or is out of order, and -1 for want of memory. watch hears every few seconds what share is done, roughly. */
int64_t turns_with_flows(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, int32_t *flow, Watch watch) {
    return turns(n, m, p, q, k, up, down, x, flow, 0, watch);
}

/* The same without the flows. */
int64_t turns_least(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, Watch watch) {
    int32_t *flow = calloc(m + 1, 4);
    int64_t bad = flow ? turns_with_flows(n, m, p, q, k, up, down, x, flow, watch) : -1;
    free(flow);
    return bad;
}

/* As turns_least, but it stops once what's left looks worth less than a share `enough` of the price, .005 say. The price may then be a little
   over the least, by a share that isn't proved. */
int64_t turns_near(int64_t n, int64_t m, const int32_t *p, const int32_t *q, const int32_t *k, const int32_t *up, const int32_t *down, int32_t *x, double enough, Watch watch) {
    int32_t *flow = calloc(m + 1, 4);
    int64_t bad = flow ? turns(n, m, p, q, k, up, down, x, flow, enough, watch) : -1;
    free(flow);
    return bad;
}
