// Nicolas Diminich
#include "tensor.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

tensor_t *tensor_alloc(int32_t *shape, int32_t ndim) {
    if (ndim < 1 || ndim > MAX_DIM) {
        fprintf(stderr, "Errore: numero di dimensioni (%d) non supportato, max è %d\n", ndim, MAX_DIM);
        exit(1);
    }
    
    int numel = 1;
    for(int i = 0; i < ndim; i++){
        if (shape[i] <= 0) {
             fprintf(stderr, "Errore: dimensione invalida (%d), deve essere > 0\n", shape[i]);
             exit(1);
        }
        numel *= shape[i];
    }

    tensor_t *t = (tensor_t *)malloc(sizeof(tensor_t));
    if (!t) {
        fprintf(stderr, "Errore: malloc fallita\n");
        exit(1);
    }
    t->ndim = ndim;
    memcpy(t->shape, shape, ndim * sizeof(int32_t));
    t->refcount = 1;
    t->is_mmap = false;
    t->fd = -1;
    t->mmap_size = 0;
    t->mmap_ptr = NULL;

    numel = tensor_numel(t);
    t->data = (float *)malloc(numel * sizeof(float));
    if (!t->data) {
        free(t);
        fprintf(stderr, "Errore: malloc fallita per data\n");
        exit(1);
    }

    return t;
}




void tensor_incref(tensor_t *t) {

    if (t) {
        t->refcount++;
    }
}

void tensor_decref(tensor_t *t) {
    if (!t) return;

    t->refcount--;
    if (t->refcount == 0) {
        if (t->is_mmap) {
            munmap(t->mmap_ptr, t->mmap_size);  // usa mmap_ptr, non t->data!
            if (t->fd != -1) close(t->fd);
        } else {
            free(t->data);
        }
        free(t);
    }
}


int tensor_numel(const tensor_t *t){
    int numel = 1;
    for(int i = 0; i < t->ndim; i++){
        numel *= t->shape[i];
    }
    return numel;
}

void tensor_print(const tensor_t *t) {
        if (!t) {
            fprintf(stderr, "Errore: tensor è NULL\n");
            return;      
        }
    printf("Tensor(shape=[");

        for (int i = 0; i < t->ndim; i++) {
            printf("%d", t->shape[i]);
            if (i < t->ndim - 1) printf(" ");
        }
        printf("], data=[");
        int numel = tensor_numel(t);
        for (int i = 0; i < numel; i++) {
            printf("%g", t->data[i]);
            if (i < numel - 1) printf(" ");
        }
        printf("])\n");
}
