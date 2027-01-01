/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
 * Atlas at the direction of Drake Stapleton
 *
 * A stand-in libOpenCL.so.1 for testing the live runner on a machine with no OpenCL SPIR-V
 * driver. It is not a GPU. It runs each submitted kernel in Omega's software executor, named by
 * SPIR_EXECUTOR, and keeps its files in the folder named by SPIR_WORK. SPIR_FAULT=1 flips one
 * result bit, so the runner must report a wrong answer. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
typedef struct { size_t n; unsigned char *p; } Buf;
static char hp, hd, hc, hq, hm, hk; /* handles are addresses, so they never fit in 32 bits by accident */
static unsigned char *il; static size_t iln;
static Buf *args[4]; static unsigned runs;
static int put(const void *v, size_t n, size_t cap, void *out, size_t *ret) {
  if (ret) *ret = n;
  if (out) { if (cap < n) return -30; memcpy(out, v, n); }
  return 0;
}
static int puts_(const char *s, size_t cap, void *out, size_t *ret) { return put(s, strlen(s) + 1, cap, out, ret); }
int clGetPlatformIDs(unsigned n, void **p, unsigned *c) { if (c) *c = 1; if (p && n) p[0] = &hp; return 0; }
int clGetPlatformInfo(void *p, unsigned k, size_t cap, void *o, size_t *r) {
  return p != &hp ? -32 : puts_(k == 0x902 ? "Omega software executor, Intel(R) profile" : k == 0x901 ? "OpenCL 3.0 test" : "Intel(R) profile, test driver", cap, o, r);
}
int clGetDeviceIDs(void *p, unsigned long t, unsigned n, void **d, unsigned *c) { (void)t; if (p != &hp) return -32; if (c) *c = 1; if (d && n) d[0] = &hd; return 0; }
int clGetDeviceInfo(void *d, unsigned k, size_t cap, void *o, size_t *r) {
  uint64_t q; uint32_t u; size_t sg[2] = {16, 32};
  if (d != &hd) return -33;
  switch (k) {
  case 0x102b: return puts_("test driver, not a GPU", cap, o, r);
  case 0x102c: return puts_("Intel(R) profile, test driver", cap, o, r);
  case 0x102d: case 0x102f: return puts_(k == 0x102f ? "OpenCL 3.0 test" : "1", cap, o, r);
  case 0x105b: return puts_("SPIR-V_1.2", cap, o, r);
  case 0x1030: return puts_("cl_intel_required_subgroup_size cl_intel_subgroup_matrix_multiply_accumulate", cap, o, r);
  case 0x1031: { void *pl = &hp; return put(&pl, 8, cap, o, r); }
  case 0x1000: q = 4; return put(&q, 8, cap, o, r);
  case 0x101b: q = 135; return put(&q, 8, cap, o, r);
  case 0x4108: return put(sg, sizeof sg, cap, o, r);
  case 0x1001: u = 0x8086; return put(&u, 4, cap, o, r);
  case 0x100d: u = 64; return put(&u, 4, cap, o, r);
  case 0x1026: case 0x1027: case 0x1028: u = 1; return put(&u, 4, cap, o, r);
  }
  return -30;
}
void *clCreateContext(void *pr, unsigned n, void **d, void *cb, void *ud, int *e) { (void)pr; (void)cb; (void)ud; *e = n == 1 && d[0] == &hd ? 0 : -33; return &hc; }
void *clCreateCommandQueue(void *c, void *d, uint64_t f, int *e) { (void)f; *e = c == &hc && d == &hd ? 0 : -34; return &hq; }
void *clCreateBuffer(void *c, uint64_t f, size_t n, void *h, int *e) {
  Buf *b = malloc(sizeof *b); (void)f; (void)h; b->n = n; b->p = malloc(n); memset(b->p, 0xa5, n); *e = c == &hc ? 0 : -34; return b;
}
void *clCreateProgramWithIL(void *c, const void *p, size_t n, int *e) {
  uint32_t magic = 0;
  if (c != &hc) { *e = -34; return 0; }
  if (p && n >= 20) memcpy(&magic, p, 4);
  if (magic != 0x07230203) { *e = -30; return 0; }
  free(il); il = malloc(n); memcpy(il, p, iln = n); *e = 0; return &hm;
}
int clBuildProgram(void *p, unsigned n, void **d, const char *o, void *cb, void *u) { (void)n; (void)d; (void)o; (void)cb; (void)u; return p == &hm ? 0 : -44; }
int clGetProgramBuildInfo(void *p, void *d, unsigned k, size_t cap, void *o, size_t *r) { (void)p; (void)d; (void)k; return puts_("", cap, o, r); }
void *clCreateKernel(void *p, const char *name, int *e) { *e = p == &hm && il && memmem(il, iln, name, strlen(name)) ? 0 : -46; return &hk; }
int clGetKernelSubGroupInfo(void *k, void *d, unsigned q, size_t in, const void *iv, size_t cap, void *o, size_t *r) {
  size_t v = q == 0x2033 ? 16 : 1; (void)in; (void)iv; return k == &hk && d == &hd ? put(&v, 8, cap, o, r) : -48;
}
int clSetKernelArg(void *k, unsigned i, size_t n, const void *v) { if (k != &hk || i > 3) return -49; if (i < 3) { if (n != 8) return -51; memcpy(&args[i], v, 8); } return 0; }
int clEnqueueWriteBuffer(void *q, Buf *b, unsigned w, size_t off, size_t n, const void *p, unsigned ne, void *el, void *ev) {
  (void)w; (void)ne; (void)el; (void)ev; if (q != &hq || off + n > b->n) return -30; memcpy(b->p + off, p, n); return 0;
}
int clEnqueueReadBuffer(void *q, Buf *b, unsigned w, size_t off, size_t n, void *p, unsigned ne, void *el, void *ev) {
  (void)w; (void)ne; (void)el; (void)ev; if (q != &hq || off + n > b->n) return -30; memcpy(p, b->p + off, n); return 0;
}
static int file(const char *dir, const char *leaf, char *path, void *p, size_t n, int out) {
  FILE *f; size_t k; snprintf(path, 4096, "%s/drv-%d-%s", dir, (int)getpid(), leaf);
  if (!(f = fopen(path, out ? "wb" : "rb"))) return 0;
  k = out ? fwrite(p, 1, n, f) : fread(p, 1, n, f); return fclose(f) == 0 && k == n;
}
int clEnqueueNDRangeKernel(void *q, void *k, unsigned dim, const size_t *off, const size_t *g, const size_t *l, unsigned ne, void *el, void *ev) {
  const char *exe = getenv("SPIR_EXECUTOR"), *dir = getenv("SPIR_WORK"), *bad = getenv("SPIR_FAULT");
  char m[4096], a[4096], b[4096], c[4096], o[4096], ng[32], no[32]; int st = 1; pid_t pid;
  (void)off; (void)l; (void)ne; (void)el; (void)ev;
  if (q != &hq || k != &hk || dim != 1 || !exe || !dir || !args[0] || !args[1] || !args[2]) return -5;
  if (!file(dir, "m", m, il, iln, 1) || !file(dir, "a", a, args[0]->p, args[0]->n, 1) || !file(dir, "b", b, args[1]->p, args[1]->n, 1) || !file(dir, "c", c, args[2]->p, args[2]->n, 1)) return -5;
  snprintf(o, sizeof o, "%s/drv-%d-o", dir, (int)getpid()); snprintf(ng, sizeof ng, "%zu", g[0]); snprintf(no, sizeof no, "%zu", args[2]->n / 4);
  fflush(0);
  if ((pid = fork()) == 0) { execl(exe, exe, m, ng, no, o, a, b, c, (char *)0); _exit(127); }
  if (pid < 0 || waitpid(pid, &st, 0) != pid || st) { fprintf(stderr, "test driver: executor status %d\n", st); return -5; }
  if (!file(dir, "o", o, args[2]->p, args[2]->n, 0)) return -5;
  unlink(m); unlink(a); unlink(b); unlink(c); unlink(o);
  if (bad && *bad == '1') args[2]->p[args[2]->n / 2] ^= 1;
  runs++; return 0;
}
int clReleaseKernel(void *k) { return k == &hk ? 0 : -48; }
int clReleaseProgram(void *p) { return p == &hm ? 0 : -44; }
int clReleaseMemObject(Buf *b) { free(b->p); free(b); return 0; }
int clReleaseCommandQueue(void *q) { return q == &hq ? 0 : -36; }
int clReleaseContext(void *c) { fprintf(stderr, "test driver: %u kernel runs\n", runs); return c == &hc ? 0 : -34; }
