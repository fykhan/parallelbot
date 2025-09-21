/*
* ParallelBot - Parallel Language Model Inference
* FILE NAME: parallel.c
* Development Platform: Ubuntu Docker Container (Linux)
* Compilation: gcc -o parallel parallel.c -O2 -lm -lpthread
*/

#include "common.h" // some common definitions

#include <unistd.h>       // for nearly everything :)
#include <stdio.h>        // for printf, sprintf, fgets
#include <stdlib.h>       // for malloc, calloc
#include <stdint.h>       // for uint8_t and uint64_t
#include <time.h>         // for time
#include <string.h>       // for memcpy and strcmp
#include <sys/resource.h> // for rusage collection
#include <math.h>         // for sqrtf

#include "model.h"// for Llama definitions -> no need to know

int pos = 0; // global position of generation
Transformer transformer; // transformer instance to be init
Tokenizer tokenizer;     // tokenizer instance to be init
Sampler sampler;         // sampler instance to be init

// Multi-threading implementation
#include <pthread.h>
#include <semaphore.h> // for semaphore synchronization
// #include <stdbool.h>   // for boolean types if needed

// you may define global variables here
struct usage_time {
    double user_mode_time; // user mode time
    double kernel_mode_time; // kernel mode time
} *usages;

typedef struct {
    pthread_t *threads; // Array of threads
    int num_threads; // Number of threads
    sem_t done_sem; // Array of semaphores for task completion
    int *task_type; // Array to store task type for each thread (1 for mat_vec_mul, 2 for multi_head_attn, 0 for no task)
    int terminate; // Flag to terminate threads
    int *thread_ids; // Array to store thread ids
    float *mvmout; // Output of mat_vec_mul
    float *mhaout; // Output of multi_head_attn
    QuantizedTensor *vec, *mat; // Input matrices for mat_vec_mul
    int col, row; // Dimensions of input matrices
    float *q, *key_cache, *value_cache, *att; // Input matrices for multi_head_attn
    int seq_len, n_heads, head_size, kv_dim, kv_mul; // Dimensions of input matrices
    int *jobs; // Array to store job status for each thread (0 for not done, 1 for done)
    sem_t r_lock; // Read lock
    sem_t w_lock; // Write lock
    int rw_readers; // Number of readers
} ThreadPool;


ThreadPool thread_pool;

// function executed by each thread to complete mat_vec_mul
// @note: please modify the signature to what you want
void mat_vec_mul_task_func(int id) {
    // set the start and end of the block for each thread
    int block = (thread_pool.row + thread_pool.num_threads - 1) / thread_pool.num_threads;
    int start = id * block;
    int end = (id + 1) * block;
    if (end > thread_pool.row) end = thread_pool.row;
    float* out = thread_pool.mvmout;
    QuantizedTensor *vec = thread_pool.vec;
    QuantizedTensor *mat = thread_pool.mat;
    int col = thread_pool.col;
    int row = thread_pool.row;
    // perform the matrix vector multiplication
    for (int i = start; i < end; i++) {

        float val = 0.0f; // final value
        int32_t ival = 0; // integer value to be dequantized
        int in = i * col;  

        // for each column
        // GS is group size of quantization
        // Note: don't parallelize this inner loop for optimal performance
        for (int j = 0; j <= col - GS; j += GS) {
            for (int k = 0; k < GS; k++) {
                ival += ((int32_t) vec->q[j + k]) * ((int32_t) mat->q[in + j + k]); 
            }
            val += ((float) ival) * mat->s[(in + j) / GS] * vec->s[j / GS];
            ival = 0;
        }
        out[i] = val;
    }
}

// function executed by each thread to complete multi_head_attn
// @note: please modify the signature to what you want
void multi_head_attn_task_func(int id) {

    // set the start and end of the block for each thread
    int items_per_thread = (thread_pool.n_heads + thread_pool.num_threads - 1) / thread_pool.num_threads;
    int start = id * items_per_thread;
    int end = (id + 1) * items_per_thread;
    if (end > thread_pool.n_heads) end = thread_pool.n_heads;
    float* q = thread_pool.q;
    float* out = thread_pool.mhaout;
    float* key_cache = thread_pool.key_cache;
    float* value_cache = thread_pool.value_cache;
    float* att = thread_pool.att;
    int seq_len = thread_pool.seq_len;
    int head_size = thread_pool.head_size;
    int kv_dim = thread_pool.kv_dim;
    int kv_mul = thread_pool.kv_mul;
    int n_heads = thread_pool.n_heads;

    // multihead attention. iterate over all heads
    for (int h = start; h < end; h++) {
        // get the query vector for this head
        float* head_q = q + h * head_size;
        // attention scores for this head
        float* head_att = att + h * seq_len;
        // iterate over all timesteps, including the current one
        for (int t = 0; t <= pos; t++) {
            // get the key vector for this head and at this timestep
            float* head_k = key_cache + t * kv_dim + (h / kv_mul) * head_size;
            // calculate the attention score as the dot product of q and k
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) {
                score += head_q[i] * head_k[i];
            }
            score /= sqrtf(head_size);
            // save the score to the attention buffer
            head_att[t] = score;
        }

        // softmax the scores to get attention weights, from 0..pos inclusively
        softmax(head_att, pos + 1);

        // weighted sum of the values, store back into xb
        float* head_out = out + h * head_size;
        memset(head_out, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            // get the value vector for this head and at this timestep
            float* head_v = value_cache + t * kv_dim + (h / kv_mul) * head_size;
            // get the attention weight for this timestep
            float a = head_att[t];
            // accumulate the weighted value into head out
            for (int i = 0; i < head_size; i++) {
                head_out[i] += a * head_v[i];
            }
        }
    }
}
// thread function used in pthread_create
// @note: YOU CAN NOT MODIFY this FUNCTION SIGNATURE!!!
void *thr_func(void *arg) {
    int id = *(int *)arg;
    int ret; // return value of getrusage
    struct rusage thread_usage; // struct to store resource usage of thread
    while (1) {
        // Simple lock to check task status
        sem_wait(&thread_pool.w_lock);
        int should_process = (thread_pool.jobs[id] == 0 && thread_pool.task_type[id] > 0); // Check if thread should process
        int current_task = thread_pool.task_type[id]; // Get the current task
        sem_post(&thread_pool.w_lock); // Release lock

        if (should_process) {
            if (current_task == 1) { // mat_vec_mul
                mat_vec_mul_task_func(id);
                
                sem_wait(&thread_pool.w_lock); 
                thread_pool.jobs[id] = 1; // Set job status to done
                thread_pool.task_type[id] = 0; // Set task type to 0 (no task)
                sem_post(&thread_pool.w_lock); // Release lock
                
                sem_post(&thread_pool.done_sem); // Signal that task is done
            } else if (current_task == 2) { // multi_head_attn
                multi_head_attn_task_func(id);
                
                sem_wait(&thread_pool.w_lock);
                thread_pool.jobs[id] = 1; // Set job status to done
                thread_pool.task_type[id] = 0; // Set task type to 0 (no task)
                sem_post(&thread_pool.w_lock);
                
                sem_post(&thread_pool.done_sem); // Signal that task is done
            }
        }

        else if (thread_pool.terminate) {
            ret = getrusage(RUSAGE_THREAD, &thread_usage); // Get resource usage of thread
            if (ret != 0) perror("Error in getting resource usage of thread.\n");
            usages[id].user_mode_time = (thread_usage.ru_utime.tv_sec + thread_usage.ru_utime.tv_usec/1000000.0); // Store user mode time
            usages[id].kernel_mode_time = (thread_usage.ru_stime.tv_sec + thread_usage.ru_stime.tv_usec/1000000.0); // Store kernel mode time
            sem_wait(&thread_pool.w_lock);
            thread_pool.jobs[id] = 1; // Set job status to done
            thread_pool.task_type[id] = 0; // Set task type to 0 (no task)
            sem_post(&thread_pool.w_lock); // Release lock
            sem_post(&thread_pool.done_sem); // Signal that task is done
            return NULL;
        }
        
        usleep(100); // Sleep for 100 microseconds, so other threads are scheduled
    }
    return NULL;
}

// function to initialize thread pool
// @note: YOU CAN NOT MODIFY this FUNCTION SIGNATURE!!!
void init_thr_pool(int num_thr) {
    memset(&thread_pool, 0, sizeof(ThreadPool));  // Clear the structure first
    thread_pool.num_threads = num_thr; // Set number of threads
    thread_pool.threads = malloc(num_thr * sizeof(pthread_t)); // Allocate memory for threads
    thread_pool.thread_ids = malloc(num_thr * sizeof(int)); // Allocate memory for thread ids 
    thread_pool.task_type = malloc(num_thr * sizeof(int)); // Allocate memory for task type
    thread_pool.jobs = malloc(num_thr * sizeof(int)); // Allocate memory for job status
    usages = malloc(num_thr * sizeof(struct usage_time)); // Allocate memory for resource usage
    thread_pool.rw_readers = 0; // Initialize number of readers
    sem_init(&thread_pool.w_lock, 0, 1); // Initialize write lock
    sem_init(&thread_pool.r_lock, 0, 1); // Initialize read lock

    if (!thread_pool.threads || !thread_pool.thread_ids || !thread_pool.task_type) {
        fprintf(stderr, "Failed to allocate memory for thread pool\n");
        exit(1);
    }
    sem_init(&thread_pool.done_sem, 0, 0); // Initialize semaphore for task completion

    for (int i = 0; i < num_thr; i++) {
        thread_pool.thread_ids[i] = i; // Set thread ids
        thread_pool.jobs[i] = 0; // Set job status to 0 (not done) for all threads
        if (pthread_create(&thread_pool.threads[i], NULL, thr_func, &thread_pool.thread_ids[i]) != 0) { // Create threads
            fprintf(stderr, "Failed to create thread %d\n", i);
            exit(1);
        }
    }
}

// function to close thread pool
// @note: YOU CAN NOT MODIFY this FUNCTION SIGNATURE!!!
void close_thr_pool() {
    // printf("Closing thread pool\n");
    struct rusage thread_usage; // struct to store resource usage of thread
    struct rusage whole_usage; // struct to store resource usage of whole process
    int ret; // return value of getrusage
    sem_wait(&thread_pool.w_lock); // Wait for write lock
    thread_pool.terminate = 1; // Set terminate flag 
    for (int i = 0; i < thread_pool.num_threads; i++) {
        thread_pool.jobs[i] = 0; // Set job status to 0 (not done) for all threads
    }
    sem_post(&thread_pool.w_lock); // Release write lock

    for (int i = 0; i < thread_pool.num_threads; i++) {
        ret = pthread_join(thread_pool.threads[i], NULL); // Join threads
        if (ret != 0) {
            fprintf(stderr, "Failed to join thread %d\n", i);
        }
    }

    for (int i = 0; i < thread_pool.num_threads; i++) {
        printf("\033[0;32mThread %d has completed - user: %.4f s, system: %.4f s \033[0m\n", i, usages[i].user_mode_time, usages[i].kernel_mode_time);
    }

    sem_destroy(&thread_pool.done_sem); // Destroy semaphore for task completion

    ret = getrusage(RUSAGE_THREAD, &thread_usage);
    if (ret != 0) perror("Error in collecting usage of main thread.\n");
    ret = getrusage(RUSAGE_SELF, &whole_usage);
    if (ret != 0) perror("Error in collecting usage of whole process.\n");
    printf("\033[0;32mmain thread - user: %.4f s, system: %.4f s \033[0m\n", (thread_usage.ru_utime.tv_sec + thread_usage.ru_utime.tv_usec/1000000.0), (thread_usage.ru_stime.tv_sec + thread_usage.ru_stime.tv_usec/1000000.0));
    printf("\033[0;32mWhole process - user: %.4f s, system: %.4f s \033[0m\n", (whole_usage.ru_utime.tv_sec + whole_usage.ru_utime.tv_usec/1000000.0), (whole_usage.ru_stime.tv_sec + whole_usage.ru_stime.tv_usec/1000000.0));

    // free memory

    free(thread_pool.threads);
    free(thread_pool.thread_ids);
    free(thread_pool.task_type);
    free(usages);
}

// ----------------------------------------------------------------------------
// entry function for multi-threading matrix multiplication
// @note: YOU CAN NOT MODIFY this FUNCTION SIGNATURE!!!
void mat_vec_mul(float* out, QuantizedTensor *vec, QuantizedTensor *mat, int col, int row) {
    // printf("mvm: start\n");
    sem_wait(&thread_pool.w_lock); // Wait for write lock
    // set all the parameters for calculating mat_vec_mul
    thread_pool.mvmout = out; 
    thread_pool.vec = vec;
    thread_pool.mat = mat;
    thread_pool.col = col;
    thread_pool.row = row;
    
    // set the task type for each thread and set job status to 0 (not done)
    for (int i = 0; i < thread_pool.num_threads; i++) {
        thread_pool.jobs[i] = 0;
        thread_pool.task_type[i] = 1;
    }
    sem_post(&thread_pool.w_lock);  // Release write lock

    for (int i = 0; i < thread_pool.num_threads; i++) { // Wait for all the threads to complete
        sem_wait(&thread_pool.done_sem);
    }
}
// ----------------------------------------------------------------------------
// entry function for multi-threading multi-head-attention
// @note: YOU CAN NOT MODIFY FUNCTION SIGNATURE!!!
void multi_head_attn(
    float* out,         // output tensor [head, head_size]
    float* q,           // query tensor  [head, head_size]
    float* key_cache,   // cache of history key tensor   [kv_head, seq_len, head_size]
    float* value_cache, // cache of history value tensor [kv_head, seq_len, head_size]
    float* att,         // buffer for attention score [head, seq_len]
    int seq_len,
    int n_heads,
    int head_size,
    int kv_dim,
    int kv_mul) {
    // printf("mha: start\n");
    sem_wait(&thread_pool.w_lock); // Wait for write lock
    // set all the parameters for calculating multi_head_attn
    thread_pool.mhaout = out; 
    thread_pool.q = q;
    thread_pool.key_cache = key_cache;
    thread_pool.value_cache = value_cache;
    thread_pool.att = att;
    thread_pool.seq_len = seq_len;
    thread_pool.n_heads = n_heads;
    thread_pool.head_size = head_size;
    thread_pool.kv_dim = kv_dim;
    thread_pool.kv_mul = kv_mul;
    for (int i = 0; i < thread_pool.num_threads; i++) { // Set task type for each thread and set job status to 0 (not done)
        thread_pool.task_type[i] = 2; // Set task_type to 2 (multi_head_attn)
        thread_pool.jobs[i] = 0;
    }
    sem_post(&thread_pool.w_lock); // Release write lock
    for (int i = 0; i < thread_pool.num_threads; i++) {
        sem_wait(&thread_pool.done_sem); // Wait for each thread to complete
        // printf("mha: thread %d completed\n", i);
    }

    // printf("mha: end\n");
}
// End of multi-threading implementation

// ----------------------------------------------------------------------------
// forward Transformer
float* forward(Transformer* transformer, int token, int pos) {

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    memcpy(x, w->token_embedding_table + token*dim, dim * sizeof(float));

    // forward all the layers
    for(int l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);

        // qkv matmuls for this position
        quantize(&s->xq, s->xb, dim);
        mat_vec_mul(s->q, &s->xq, w->wq + l, dim, dim);
        mat_vec_mul(s->k, &s->xq, w->wk + l, dim, kv_dim);
        mat_vec_mul(s->v, &s->xq, w->wv + l, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        for (int i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }

        // save key,value at this time step (pos) to our kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        float* key_cache_row = s->key_cache + loff + pos * kv_dim;
        float* value_cache_row = s->value_cache + loff + pos * kv_dim;
        memcpy(key_cache_row, s->k, kv_dim * sizeof(*key_cache_row));
        memcpy(value_cache_row, s->v, kv_dim * sizeof(*value_cache_row));

        multi_head_attn(s->xb, s->q, s->key_cache + loff, s->value_cache + loff, s->att, 
            p->seq_len, p->n_heads, head_size, kv_dim, kv_mul);

        // final matmul to get the output of the attention
        quantize(&s->xq, s->xb, dim);
        mat_vec_mul(s->xb2, &s->xq, w->wo + l, dim, dim);

        // residual connection back into x
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        quantize(&s->xq, s->xb, dim);
        mat_vec_mul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
        mat_vec_mul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        // final matmul to get the output of the ffn
        quantize(&s->hq, s->hb, hidden_dim);
        mat_vec_mul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);

        // residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    quantize(&s->xq, x, dim);
    mat_vec_mul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// generation loop, you're not allowed to modify this part
void generate(char *prompt) {
    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+6) * sizeof(int)); // +6 reserved for prompt template
    encode(&tokenizer, prompt, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    int next;        // place holder for next token
    int token = prompt_tokens[0]; // place holder of prev token, kickoff as prompt_tokens[0]
    int end_pos = pos + MAX_NEW_TOKENS + num_prompt_tokens;
    int start_pos = pos;
    long start_time = 0; // to be lazy iniialzied
    while (pos < end_pos) {

        // forward the transformer to get logits for the next token
        float* logits = forward(&transformer, token, pos);

        if (pos < start_pos + num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos - start_pos + 1];
        } else if (pos == end_pos - 2) {
            // reaching the end, force it to close by <|im_end|>
            next = 2; // := <|im_end|>
        } else {
            // otherwise sample the next token from the logits
            next = sample(&sampler, logits);
        }

        pos++;

        // print the token as string, decode it with the Tokenizer object
        char* piece = decode(&tokenizer, token, next);
        if (pos >= num_prompt_tokens) {
            safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }

        token = next;

        // init the timer here because the first iteration can be slower
        if (start_time == 0) { start_time = time_in_ms(); }
    }
    printf("\n");

    long end_time = time_in_ms();
    // \033[0;32m set color to green and \033[0m reset to default, they won't be generate by LLM
    fprintf(stdout, "\033[0;32mlength: %d, speed (tok/s): %.4f \033[0m\n", 
        pos, (pos - start_pos) / (float) (end_time - start_time) * 1000);
    
    free(prompt_tokens);
}

int main(int argc, char *argv[]) {

    // default parameters
    char *model_path     = "model.bin";  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature    = 0.6f;  // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp           = 0.9f;  // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    char *prompt         = NULL;  // prompt strings
    int num_prompt       = 0; // number of prompts
    uint64_t rng_seed    = 0; // seed rng with time by default
    int num_thr          = 0;

    if (argc == 4) {
        num_thr  = atoi(argv[1]);
        rng_seed = atoi(argv[2]);
        prompt   = argv[3];
    } else {
        fprintf(stderr, "Usage:   ./seq <num_thr> <seed> <prompt>\n");
        fprintf(stderr, "Example: ./seq 4 42 \"What is Fibonacci Number?\"\n");
        fprintf(stderr, "Note:    <prompt> must be quoted with \"\", only one prompt supported\n");
        exit(1);
    }

    // parameter validation/overrides
    if (num_thr <= 0 || num_thr > 16) { 
        fprintf(stderr, "num_thr must between 1 and 16 \n");
        exit(EXIT_FAILURE);
    }
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);

    // build the Transformer via the model .bin file
    build_transformer(&transformer, model_path);
    // build the Tokenizer via the tokenizer .bin file
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    // build the Sampler
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    // initialize thread pool
    init_thr_pool(num_thr);

    printf("user: %s \n", prompt);
    // perform multi-threading generation
    generate(prompt);
    
    // close thread pool
    close_thr_pool();

    // memory and file handles cleanup
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}