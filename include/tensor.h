// Nicolas Diminich

#ifndef TENSOR_H
#define TENSOR_H
#define MAX_DIM 2
#include <stdbool.h>
#include <sys/types.h>
#include <stdint.h>

struct tensor {
    float    *data;
    int32_t   shape[MAX_DIM];
    int32_t   ndim;
    int       refcount;
    bool      is_mmap;   
    int       fd;
    off_t    mmap_size;
    void    *mmap_ptr; // puntatore alla memoria mappata
};


struct on_disk_tensor {
    int32_t shape[MAX_DIM];
    int32_t ndim;
    off_t   data_offset;
};


typedef struct tensor tensor_t;
typedef struct on_disk_tensor on_disk_tensor_t;

/* Alloca un tensore con shape valida (1 <= ndim <= MAX_DIM e dimensioni positive), dati non inizializzati e refcount=1; termina il programma su shape invalida o malloc fallita. */
tensor_t *tensor_alloc(int32_t *shape, int32_t ndim);

/* Incrementa il refcount di t; non fa nulla se t e' NULL. */
void      tensor_incref(tensor_t *t);

/* Decrementa il refcount; a zero libera i dati con munmap se is_mmap, altrimenti con free, e libera la struttura. */
void      tensor_decref(tensor_t *t);

/* Restituisce il numero totale di elementi, prodotto delle dimensioni di shape. */
int       tensor_numel(const tensor_t *t);

/* Stampa t nel formato Tensor(shape=[...], data=[...]) senza modificarne il refcount. */
void      tensor_print(const tensor_t *t);

#endif
