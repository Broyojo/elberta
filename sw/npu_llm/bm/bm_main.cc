// Bare-metal entry for npu-llm on the RTL SoC (machine mode, physical addresses, Chipyard htif_nano runtime).
// The model is linked into the image (embed.S) and the command line is fixed at build time (BM_ARGS).
#include <cstdio>
#include <cstring>
#include <vector>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <sys/types.h>

int npu_llm_main(int argc, char **argv);
extern "C" void nl_tile_worker(int hart);

// secondary harts (multi-tile SoCs): serve as NPU tiles 1.. once npu-llm --tiles T sets up the team
extern "C" void __main(void) {
  uint64_t h;
  asm volatile("csrr %0, mhartid" : "=r"(h));
  nl_tile_worker((int)h);
  for (;;) asm volatile("wfi");
}

// pieces of a hosted C/C++ runtime that the htif_nano environment lacks
extern "C" {
void *__dso_handle = &__dso_handle;
int mkdir(const char *, mode_t) { errno = ENOSYS; return -1; }
int posix_memalign(void **p, size_t align, size_t size) {
  // over-allocate and keep the raw pointer just below the aligned block (freed by the matching free shim)
  void *raw = malloc(size + align + sizeof(void *));
  if (!raw) return ENOMEM;
  uintptr_t a = ((uintptr_t)raw + sizeof(void *) + align - 1) & ~(uintptr_t)(align - 1);
  ((void **)a)[-1] = raw;
  *p = (void *)a;
  return 0;
}
}

#ifndef BM_ARGS
#define BM_ARGS "--prompt-ids 760,312,314,1000,7 -n 8 --ctx 128"
#endif

int main() {
  asm volatile("csrs mstatus, %0" ::"r"(3ul << 15));  // mstatus.XS: enable the accelerator (Xnpu)
  setvbuf(stdout, nullptr, _IONBF, 0);                // the htif exit path does not flush stdio buffers
  setvbuf(stderr, nullptr, _IONBF, 0);
  static char args[] = "npu-llm embedded " BM_ARGS;
  std::vector<char *> argv;
  for (char *t = strtok(args, " "); t; t = strtok(nullptr, " ")) argv.push_back(t);
  argv.push_back(nullptr);
  int r = npu_llm_main((int)argv.size() - 1, argv.data());
  printf("npu-llm bare metal: exit %d\n", r);
  return r;
}
