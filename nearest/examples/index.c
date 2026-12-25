/* Prints the index that `index.rs` writes, without a library: a pointer is the distance from
 * its own address to what it points to, and a list has its length there, right before its
 * elements. This reads the file on a little-endian machine, and trusts it: `nearest::view`
 * checks one. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SIZE (1 << 16)

typedef int32_t near;
#define AT(pointer) ((const int32_t *)((const char *)&(pointer) + (pointer)))

struct word { near text, lines; };
struct index { near words; };

int main(int argc, char **argv) {
  FILE *in = argc == 2 ? fopen(argv[1], "rb") : NULL;
  struct index *index = malloc(SIZE);
  assert(in && index && fread(index, 1, SIZE, in) > 0 && "the path of a file");

  const int32_t *words = AT(index->words);
  const struct word *word = (const struct word *)(words + 1);
  for (int32_t i = 0; i < *words; i++, word++) {
    const int32_t *text = AT(word->text), *lines = AT(word->lines);
    printf("%.*s:", *text, (const char *)(text + 1));
    for (int32_t k = 1; k <= *lines; k++) printf(" %d", lines[k]);
    printf("\n");
  }
}
