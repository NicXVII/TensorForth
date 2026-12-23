// Nicolas Diminich

#include "lexer.h"
#include "stack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

lexer_t *lexer_create(const char *path)
{
    FILE *fp = fopen(path,"r");
    if (fp == NULL){
            fprintf(stderr, "Errore: impossibile aprire il file %s\n", path);
            exit(1);
    }

    fseek(fp, 0, SEEK_END);  
    long size = ftell(fp);   
    fseek(fp, 0, SEEK_SET);


    lexer_t *lexer = (lexer_t *) malloc(sizeof(lexer_t));
    if (lexer == NULL) {
        fprintf(stderr, "Errore: malloc fallita\n");
        exit(1);
    }    
    lexer->src = malloc(size + 1);
   if (lexer->src == NULL) {
        fprintf(stderr, "Errore: malloc fallita\n");
        exit(1);
    }
    size_t bytes_read = fread(lexer->src, 1, (size_t)size, fp);
    if (bytes_read != (size_t)size) {
        fprintf(stderr, "Errore: lettura del file sorgente incompleta\n");
        free(lexer->src);
        free(lexer);
        fclose(fp);
        exit(1);
    }
    lexer->src[size] = '\0';           
    lexer->len = size;
    lexer->pos = 0;

    fclose(fp);

    return lexer;

}

void lexer_free(lexer_t *lexer)
{
    if (lexer == NULL) return;


    free(lexer->src);
    free(lexer);
}

void token_free(token_t *token) {
    if (token == NULL) return;
    switch (token->type) {
        case TOKEN_TENSOR: tensor_decref(token->value.tensor); break;
        case TOKEN_STRING: free(token->value.string);          break;
        case TOKEN_OP:     // op[32] è array fisso, nessun free
        case TOKEN_EOF:    break;
    }
}

token_t lexer_next_token(lexer_t *lexer) {
    while (lexer->pos < lexer->len && isspace((unsigned char)lexer->src[lexer->pos])) {
        lexer->pos++;
    }

    if (lexer->pos >= lexer->len) {
        token_t token;
        token.type = TOKEN_EOF;
        return token;
    }

    char c = lexer->src[lexer->pos];

    if (c == '"') {
        lexer->pos++;
        size_t start = lexer->pos;

        while (lexer->pos < lexer->len && lexer->src[lexer->pos] != '"') {
            lexer->pos++;
        }
        if (lexer->pos >= lexer->len) {
            fprintf(stderr, "Errore: stringa non terminata\n");
            exit(1);
        }
        size_t len = lexer->pos - start;
        lexer->pos++;  // consuma il '"' di chiusura

        char *string = strndup(lexer->src + start, len);

        token_t token;
        token.type = TOKEN_STRING;
        token.value.string = string;
        return token;

    } else if (c == '[') {
        lexer->pos++;  // consuma '['
        float vals[MAX_TENSOR_LITERAL];
        int count = 0;


        if (lexer->pos >= lexer->len || !isspace((unsigned char)lexer->src[lexer->pos])) {
            fprintf(stderr, "Errore: tensore letterale malformato\n");
            exit(1);
        }
        while (1) {
            while (lexer->pos < lexer->len && isspace((unsigned char)lexer->src[lexer->pos]))
                lexer->pos++;

            if (lexer->pos < lexer->len && lexer->src[lexer->pos] == ']') {

                if(count == 0) {
                    fprintf(stderr, "Errore: tensore vuoto\n");
                    exit(1);
                }

                lexer->pos++;
                break;
            }
            if (lexer->pos >= lexer->len) {
                fprintf(stderr, "Errore: tensore non terminato\n");
                exit(1);
            }

            char *end;
            float val = strtof(lexer->src + lexer->pos, &end);
            if (end == lexer->src + lexer->pos) {
                fprintf(stderr, "Errore: tensore malformato\n");
                exit(1);
            }
            if (count >= MAX_TENSOR_LITERAL) {
                fprintf(stderr, "Errore: troppi elementi nel tensore\n");
                exit(1);
            }
            vals[count++] = val;
            lexer->pos = end - lexer->src;
            if (lexer->pos >= lexer->len || !isspace((unsigned char)lexer->src[lexer->pos])) {
                fprintf(stderr, "Errore: tensore letterale malformato\n");
                exit(1);
            }

        }

        int shape[] = {count};
        tensor_t *tensor = tensor_alloc(shape, 1);
        for (int i = 0; i < count; i++)
            tensor->data[i] = vals[i];

        token_t token;
        token.type = TOKEN_TENSOR;
        token.value.tensor = tensor;
        return token;

    } else {
        size_t start = lexer->pos;

        while (lexer->pos < lexer->len && !isspace((unsigned char)lexer->src[lexer->pos])) {
            lexer->pos++;
        }

        size_t len = lexer->pos - start;
        if (len >= sizeof(((token_t *)0)->value.op)) {
            fprintf(stderr, "Errore: token troppo lungo\n");
            exit(1);
        }

        token_t token;
        token.type = TOKEN_OP;
        strncpy(token.value.op, lexer->src + start, len);
        token.value.op[len] = '\0';
        return token;
    }
}