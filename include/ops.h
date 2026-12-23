// Nicolas Diminich
#ifndef OPS_H
#define OPS_H

#include "stack.h"


/* Interpreta il token op ed esegue l'operatore corrispondente sullo stack. */
void execute_op(const char *op, tf_stack_t *stack);
/* Operatori aritmetici */
void op_add(tf_stack_t *stack);   /* + ( b a -- a+b ) somma elemento per elemento */
void op_sub(tf_stack_t *stack);   /* - ( b a -- a-b ) differenza elemento per elemento */
void op_mul(tf_stack_t *stack);   /* * ( b a -- a*b ) prodotto elemento per elemento */

/* Operatori di confronto */
void op_lt(tf_stack_t *stack);    /* < ( b a -- a<b ) confronto elemento per elemento */
void op_gt(tf_stack_t *stack);    /* > ( b a -- a>b ) confronto elemento per elemento */
void op_eq(tf_stack_t *stack);    /* = ( b a -- a=b ) uguaglianza elemento per elemento */

/* Operatori logici */
void op_and(tf_stack_t *stack);    /* & ( b a -- a&b ) AND elemento per elemento */
void op_or(tf_stack_t *stack);     /* | ( b a -- a|b ) OR elemento per elemento */
void op_not(tf_stack_t *stack);    /* ! ( a -- !a ) negazione elemento per elemento */
void op_select(tf_stack_t *stack); /* $ ( b a m -- m?a:b ) selezione tramite maschera */

/* Operatori per tensori */
void op_matmul(tf_stack_t *stack); /* @ ( b a -- a@b ) prodotto matriciale tra tensori 2D compatibili */
void op_dot(tf_stack_t *stack);    /* . ( b a -- a.b ) prodotto scalare tra tensori 1D */
void op_conv(tf_stack_t *stack);   /* c ( a kernel -- a' ) convoluzione 2D */

/* Operazioni sulla forma */
void op_reshape(tf_stack_t *stack); /* r ( a s -- a' ) reimposta la forma secondo s */
void op_ravel(tf_stack_t *stack);   /* _ ( a -- a' ) appiattisce a in un vettore 1D */
void op_shape(tf_stack_t *stack);   /* # ( a -- #a ) restituisce un vettore con la forma */

/* Operazioni casuali */
void op_rand(tf_stack_t *stack); /* ? ( s -- a ) crea un tensore con valori casuali */

/* Operazioni elemento per elemento */
void op_relu(tf_stack_t *stack); /* R ( a -- relu(a) ) sostituisce i negativi con 0 */
void op_min(tf_stack_t *stack);  /* m ( b a -- min(a,b) ) minimo elemento per elemento */
void op_max(tf_stack_t *stack);  /* M ( b a -- max(a,b) ) massimo elemento per elemento */

/* Operazioni di riduzione */
void op_sum(tf_stack_t *stack); /* S ( a -- S(a) ) somma tutti gli elementi */

/* Operazioni di filling */
void op_fill(tf_stack_t *stack); /* f ( s v -- a ) crea un tensore riempiendo con v */

/* Operazioni di utilità stack */
void op_dup(tf_stack_t *stack);  /* d ( a -- a a ) duplica la cima */
void op_swap(tf_stack_t *stack); /* s ( b a -- a b ) scambia i primi due elementi */
void op_over(tf_stack_t *stack); /* o ( b a -- b a b ) duplica il secondo elemento */
void op_drop(tf_stack_t *stack); /* D ( a -- ) rimuove la cima e libera il riferimento */

/* I/O operations */
void op_print(tf_stack_t *stack);     /* p ( a -- ) stampa il tensore e lo consuma */
void op_read_pgm(tf_stack_t *stack);  /* ( ( filename -- tensor ) legge un'immagine PGM */
void op_write_pgm(tf_stack_t *stack); /* ) ( a filename -- ) scrive un'immagine PGM */
void op_read_bin(tf_stack_t *stack);  /* { ( filename -- tensor ) legge un tensore binario */
void op_save_bin(tf_stack_t *stack);  /* } ( a filename -- ) salva un tensore binario */
#endif
