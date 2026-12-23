// Nicolas Diminich

#ifndef STACK_H
#define STACK_H

#include "tensor.h"
#include <stdbool.h>

#define MAX_STACK_SIZE 2048

typedef enum {
    STACK_TENSOR,
    STACK_STRING
} stack_item_type;

typedef struct {
    stack_item_type type;
    union {
        tensor_t *tensor;
        char     *string;
    } value;
} stack_item_t;

typedef struct {
    stack_item_t items[MAX_STACK_SIZE];
    int          top;
} tf_stack_t;


/* Inizializza lo stack vuoto (top = -1). */
void      stack_init(tf_stack_t *stack);

/* Restituisce true se lo stack non contiene elementi. */
bool      stack_is_empty(tf_stack_t *stack);

/* Inserisce un tensore in cima e incrementa il refcount; termina se lo stack e' pieno o tensor e' NULL. */
void      stack_push_tensor(tf_stack_t *stack, tensor_t *tensor);

/* Inserisce una copia della stringa in cima; termina se lo stack e' pieno o string e' NULL. */
void      stack_push_string(tf_stack_t *stack, const char *string);

/* Rimuove e restituisce il tensore in cima; NON decrementa il refcount, a carico del chiamante. */
tensor_t *stack_pop_tensor(tf_stack_t *stack);

/* Rimuove e restituisce la stringa in cima; l'ownership passa al chiamante, che deve usare free. */
char     *stack_pop_string(tf_stack_t *stack);

/* Restituisce l'elemento in cima senza rimuoverlo. */
stack_item_t *stack_peek(tf_stack_t *stack);

/* Libera tutti gli elementi rimasti (decref dei tensori e free delle stringhe). */
void stack_free(tf_stack_t *stack);
#endif
