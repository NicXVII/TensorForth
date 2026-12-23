// Nicolas Diminich

#ifndef LEXER_H
#define LEXER_H

#include "tensor.h"
#include <stddef.h>

#define MAX_TENSOR_LITERAL 10000 // numero max float in tensore

typedef enum {
    TOKEN_TENSOR,
    TOKEN_STRING,
    TOKEN_OP,
    TOKEN_EOF
} token_type_t;   

typedef struct {
    token_type_t type;   
    union {
        tensor_t *tensor;
        char     *string;
        char      op[32];
    } value;
} token_t;  

typedef struct {
    char *src;
    size_t      len;
    size_t      pos;
} lexer_t;


/* Apre il file indicato, carica il contenuto in memoria e inizializza pos=0. */
lexer_t *lexer_create(const char *src);

/* Libera il buffer sorgente e la struttura lexer. */
void    lexer_free(lexer_t *lexer);

/* Legge il prossimo token: stringhe tra doppi apici, tensori [ n1 n2 ... ], operatori o EOF; termina su sintassi malformata. */
token_t lexer_next_token(lexer_t *lexer);

/* Libera le risorse possedute dal token, inclusi tensori e stringhe. */
void    token_free(token_t *token);
#endif
