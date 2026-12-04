/* A neighbour that keeps one core busy: spins until killed. */
int main(void) { volatile unsigned long x = 0; for (;;) x++; }
