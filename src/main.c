// Nicolas Diminich main.c
#include "lexer.h"
#include "stack.h"
#include "ops.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    if (argc != 2) {
        fprintf(stderr, "Uso: %s <file_sorgente>\n", argv[0]);
        exit(1);
    }

    lexer_t *lex = lexer_create(argv[1]);

    tf_stack_t stack;
    stack_init(&stack);

    token_t tok;
    while ((tok = lexer_next_token(lex)).type != TOKEN_EOF) {
        switch (tok.type) {
            case TOKEN_TENSOR:
                stack_push_tensor(&stack, tok.value.tensor);
                break;
            case TOKEN_STRING:
                stack_push_string(&stack, tok.value.string);
                break;
            case TOKEN_OP:
                execute_op(tok.value.op, &stack);
                break;
            default:
                break;
        }
        token_free(&tok);
    }
    stack_free(&stack);
    lexer_free(lex);
    return 0;
}
