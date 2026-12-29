/* Memory that carries on into files. Once the big blocks in use pass a limit, further ones live in files, which the system
   reads and writes as they're used and drops from memory when it runs short. The limit starts at none, and then this is malloc. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#ifdef _WIN32
#define NOGDI
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#define SHARED __declspec(dllexport)

static ptrdiff_t pread(int file, void *into, size_t bytes, int64_t from) {
    OVERLAPPED where = {.Offset = (DWORD)from, .OffsetHigh = (DWORD)(from >> 32)};
    DWORD got = 0;
    if (!ReadFile((HANDLE)_get_osfhandle(file), into, bytes > 1u << 30 ? 1u << 30 : (DWORD)bytes, &got, &where) && GetLastError() != ERROR_HANDLE_EOF)
        return -1;
    return got;
}
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#define SHARED
#endif

#define BIG ((size_t)16 << 20)
#define MOST_BLOCKS 4096

typedef struct {
    void *at;
    size_t size;
    int filed;
#ifdef _WIN32
    HANDLE file, map;
#endif
} Block;

static struct {
    size_t limit, held, filed, most_filed;
    char folder[2048];
    Block blocks[MOST_BLOCKS];
    int count, made;
    pthread_mutex_t lock;
} spill = {.lock = PTHREAD_MUTEX_INITIALIZER};

#ifdef __APPLE__
#define made_room ftruncate
#elif !defined _WIN32
#define made_room(file, size) posix_fallocate(file, 0, size)
#endif

static int in_memory(Block *b) {
#ifdef _WIN32
    b->at = VirtualAlloc(NULL, b->size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    b->at = mmap(NULL, b->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b->at == MAP_FAILED)
        b->at = NULL;
#ifdef MADV_HUGEPAGE
    else
        madvise(b->at, b->size, MADV_HUGEPAGE);
#endif
#endif
    return b->at != NULL;
}

static int in_a_file(Block *b) {
#ifdef _WIN32
    char name[2200];
    wchar_t wide[2200];
    snprintf(name, sizeof name, "%s\\%lu-%d.memory", spill.folder, GetCurrentProcessId(), spill.made++);
    MultiByteToWideChar(CP_UTF8, 0, name, -1, wide, 2200);
    b->file = CreateFileW(wide, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (b->file == INVALID_HANDLE_VALUE)
        return 0;
    b->map = CreateFileMappingW(b->file, NULL, PAGE_READWRITE, (DWORD)(b->size >> 32), (DWORD)b->size, NULL);
    b->at = b->map ? MapViewOfFile(b->map, FILE_MAP_ALL_ACCESS, 0, 0, b->size) : NULL;
    if (!b->at) {
        if (b->map)
            CloseHandle(b->map);
        CloseHandle(b->file);
    }
#else
    char name[2200];
    snprintf(name, sizeof name, "%s/XXXXXX", spill.folder);
    int file = mkstemp(name);
    if (file < 0)
        return 0;
    unlink(name);
    b->at = made_room(file, (off_t)b->size) ? MAP_FAILED : mmap(NULL, b->size, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    close(file);
    if (b->at == MAP_FAILED)
        b->at = NULL;
#endif
    return b->at != NULL;
}

static void let_go(Block *b) {
#ifdef _WIN32
    if (b->filed) {
        UnmapViewOfFile(b->at);
        CloseHandle(b->map);
        CloseHandle(b->file);
    } else
        VirtualFree(b->at, 0, MEM_RELEASE);
#else
    munmap(b->at, b->size);
#endif
}

/* Zeroed, as fresh pages are. */
static void *big_block(size_t size) {
    pthread_mutex_lock(&spill.lock);
    Block b = {.size = size, .filed = spill.held + size > spill.limit};
    int good = spill.count < MOST_BLOCKS && (b.filed ? in_a_file(&b) : in_memory(&b));
    if (good) {
        *(b.filed ? &spill.filed : &spill.held) += size;
        if (spill.filed > spill.most_filed)
            spill.most_filed = spill.filed;
        spill.blocks[spill.count++] = b;
    } else
        fprintf(stderr, "no room for %.1f GB more in %s\n", size / 1e9, spill.folder);
    pthread_mutex_unlock(&spill.lock);
    return good ? b.at : NULL;
}

/* Takes the block at p off the list, or only looks it up. Size 0 if it isn't one of ours. */
static Block block_at(void *p, int take) {
    Block found = {0};
    if (!p || ((uintptr_t)p & 4095))
        return found;
    pthread_mutex_lock(&spill.lock);
    for (int i = 0; i < spill.count; i++)
        if (spill.blocks[i].at == p) {
            found = spill.blocks[i];
            if (take) {
                *(found.filed ? &spill.filed : &spill.held) -= found.size;
                spill.blocks[i] = spill.blocks[--spill.count];
            }
            break;
        }
    pthread_mutex_unlock(&spill.lock);
    return found;
}

static void *spill_malloc(size_t size) {
    return spill.limit && size >= BIG ? big_block(size) : malloc(size);
}

static void *spill_calloc(size_t n, size_t each) {
    return spill.limit && each && n <= SIZE_MAX / each && n * each >= BIG ? big_block(n * each) : calloc(n, each);
}

static void spill_free(void *p) {
    Block b = block_at(p, 1);
    if (b.size)
        let_go(&b);
    else
        free(p);
}

static void *spill_realloc(void *p, size_t size) {
    Block b = block_at(p, 0);
    if (!b.size)
        return p ? realloc(p, size) : spill_malloc(size);
    void *fresh = spill_malloc(size);
    if (fresh) {
        memcpy(fresh, p, size < b.size ? size : b.size);
        spill_free(p);
    }
    return fresh;
}

/* The same four in the shape numpy asks for. */
SHARED void *spill_numpy_malloc(void *_, size_t size) { return spill_malloc(size); }
SHARED void *spill_numpy_calloc(void *_, size_t n, size_t each) { return spill_calloc(n, each); }
SHARED void *spill_numpy_realloc(void *_, void *p, size_t size) { return spill_realloc(p, size); }
SHARED void spill_numpy_free(void *_, void *p, size_t size) { spill_free(p); }

SHARED void spill_past(const char *folder, int64_t limit) {
    snprintf(spill.folder, sizeof spill.folder, "%s", folder);
    spill.limit = (size_t)limit;
}

SHARED int64_t spill_most(void) { return (int64_t)spill.most_filed; }

#define malloc spill_malloc
#define calloc spill_calloc
#define realloc spill_realloc
#define free spill_free
