# Programación en GPU (CUDA C++)

* **`1_vector_add`**: Se introduce el cómputo paralelo en GPU mediante la suma básica de dos vectores ($C = A + B$), abarcando la gestión de memoria entre CPU y GPU y la asignación de hilos y bloques.

* **`2_matrix_mul_naive`**: Implementa la multiplicación estándar de matrices ($C = A \times B$) paralelizándola por elementos con una complejidad computacional de $\mathcal{O}(N^3)$, aunque limitada por la alta latencia de los accesos repetitivos a la memoria global.

* **`3_matrix_mul_tiling`**: Optimiza la multiplicación matricial utilizando memoria compartida mediante tiling para reducir los accesos a memoria global; aunque mantiene la misma complejidad teórica de $\mathcal{O}(N^3)$, acelera  el rendimiento y representa el principio interno que utilizan frameworks de Deep Learning como PyTorch para ejecutar estas operaciones.
