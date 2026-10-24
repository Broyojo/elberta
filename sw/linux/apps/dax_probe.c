// FPGA Linux: map a file (the DAX-mounted model) MAP_SHARED and MAP_PRIVATE read-only, touch every page,
// unmap; prints mmap errors and the sums (check dmesg for "Bad page map" after each case).
//   dax_probe <file> [MB to touch]
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static void one(int fd, size_t n, int flags, const char *name) {
  void *p = mmap(NULL, n, PROT_READ, flags, fd, 0);
  if (p == MAP_FAILED) { printf("%s: mmap failed: %s\n", name, strerror(errno)); return; }
  uint64_t s = 0;
  for (size_t o = 0; o < n; o += 4096) s += ((volatile uint8_t *)p)[o];
  printf("%s: mapped %zu MB at %p, sum %llu\n", name, n >> 20, p, (unsigned long long)s);
  munmap(p, n);
  printf("%s: unmapped\n", name);
}
int main(int argc, char **argv) {
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  struct stat st; fstat(fd, &st);
  size_t n = argc > 2 ? (size_t)atoi(argv[2]) << 20 : (size_t)st.st_size;
  if (n > (size_t)st.st_size) n = st.st_size;
  one(fd, n, MAP_SHARED, "shared");
  one(fd, n, MAP_SHARED | MAP_POPULATE, "shared+populate");
  one(fd, n, MAP_PRIVATE, "private");
  one(fd, n, MAP_PRIVATE | MAP_POPULATE, "private+populate");
  return 0;
}
