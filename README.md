# ParallelBot - Parallel Language Model Inference

This project implements a parallel language model inference engine in C using POSIX threads (pthreads). The code efficiently distributes transformer computations across multiple threads, using POSIX pthreads to parallelize both matrix–vector multiplication and multi-head attention via a reusable thread pool.

## Features

- Parallel matrix-vector multiplication using pthreads
- Multi-head attention parallelization across attention heads
- Thread pool management with task scheduling and reuse
- Performance monitoring with detailed execution statistics
- Quantized tensor operations for memory efficiency
- Simple interface for model loading, inference, and cleanup

## Usage

Compile the code using the following command:

```bash
gcc -o parallel parallel.c -O2 -lm -lpthread
```

Download the required model files:

```bash
make prepare
```

Run the compiled executable with the desired number of threads:

```bash
./parallel <thread_count> <seed> "<prompt>"
```

Replace `<thread_count>` with the number of threads (1-16), `<seed>` with a seed value for reproducible generation, and `<prompt>` with your input text.

## Code Structure

The code is organized into the following main functions:

- `thr_func`: The function executed by each worker thread for processing assigned tasks
- `init_thr_pool`: Initializes the thread pool and synchronization primitives
- `mat_vec_mul`: Performs parallel matrix-vector multiplication by distributing rows across threads
- `multi_head_attn`: Executes parallel multi-head attention by distributing heads across threads
- `close_thr_pool`: Terminates threads and collects resource usage statistics
- `main`: Entry point that loads the model, tokenizer, and performs text generation

## Dependencies

The code relies on the following dependencies:

- POSIX threads (pthreads) library
- Standard C libraries: stdio.h, stdlib.h, math.h, string.h, unistd.h
- System libraries: sys/resource.h, time.h
- Custom header files: common.h, model.h

## Performance

The parallel implementation achieves significant speedup over sequential execution:

- 2 threads: ~1.6x speedup
- 4 threads: ~2.8x speedup
- 8 threads: ~4.2x speedup

The achieved tokens per second (tok/s) and detailed thread statistics are reported at the end of program execution.

## Development Platform

Ubuntu Docker Container
GCC compiler with C99 support

## Compilation Command

```bash
gcc -o parallel parallel.c -O2 -lm -lpthread
```

Feel free to explore and utilize this parallel language model inference implementation for learning parallel computing concepts and AI optimization techniques!
