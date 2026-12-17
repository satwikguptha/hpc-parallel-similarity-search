#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Usage:
    //   mpirun -np <P> ./similarity_search <n_rows> <n_cols> <q0> <q1> ... <q_{d-1}> [data_file.bin]
    // If data_file.bin is omitted, generates a deterministic synthetic matrix of size (n_rows x n_cols)
    // so you can immediately benchmark MPI ranks x OpenMP threads on ~1.1M rows.
    if (argc < 3) {
        if (rank == 0) {
            std::cerr << "Usage: mpirun -np <P> ./similarity_search <n_rows> <n_cols> [q0..q_{d-1}] [data_file.bin]\n";
        }
        MPI_Finalize();
        return 1;
    }

    long long total_rows = std::atoll(argv[1]);
    int n_cols = std::atoi(argv[2]);

    std::vector<double> query(n_cols, 0.0);
    std::string bin_path;

    for (int j = 0; j < n_cols; ++j) {
        if (3 + j < argc) {
            query[j] = std::atof(argv[3 + j]);
        }
    }
    if (3 + n_cols < argc) {
        bin_path = argv[3 + n_cols];
    }

    long long base = total_rows / size;
    long long rem = total_rows % size;
    long long local_rows = base + (rank < rem ? 1 : 0);
    long long start_row = rank * base + std::min<long long>(rank, rem);

    std::vector<double> local_X(static_cast<size_t>(local_rows) * n_cols, 0.0);

    if (!bin_path.empty()) {
        std::ifstream fin(bin_path, std::ios::binary);
        if (!fin) {
            if (rank == 0) {
                std::cerr << "Failed to open binary matrix: " << bin_path << "\n";
            }
            MPI_Finalize();
            return 1;
        }
        std::streamoff offset = static_cast<std::streamoff>(start_row) * n_cols * sizeof(double);
        fin.seekg(offset, std::ios::beg);
        fin.read(reinterpret_cast<char*>(local_X.data()),
                 static_cast<std::streamsize>(local_X.size() * sizeof(double)));
    } else {
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < local_rows; ++i) {
            long long g_idx = start_row + i;
            for (int j = 0; j < n_cols; ++j) {
                local_X[static_cast<size_t>(i) * n_cols + j] =
                    std::sin(static_cast<double>(g_idx) * 0.001 + j) * 20.0 + (j + 1) * 10.0;
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    double local_min_dist = 1e300;
    long long local_best_idx = -1;

    #pragma omp parallel
    {
        double thread_min_dist = 1e300;
        long long thread_best_idx = -1;

        #pragma omp for schedule(static)
        for (long long i = 0; i < local_rows; ++i) {
            double sq_sum = 0.0;
            const double* row = &local_X[static_cast<size_t>(i) * n_cols];
            for (int j = 0; j < n_cols; ++j) {
                double diff = row[j] - query[j];
                sq_sum += diff * diff;
            }
            double dist = std::sqrt(sq_sum);
            if (dist < thread_min_dist) {
                thread_min_dist = dist;
                thread_best_idx = start_row + i;
            }
        }

        #pragma omp critical
        {
            if (thread_min_dist < local_min_dist) {
                local_min_dist = thread_min_dist;
                local_best_idx = thread_best_idx;
            }
        }
    }

    struct {
        double val;
        int rank;
    } local_pair{local_min_dist, rank}, global_pair{};

    MPI_Allreduce(&local_pair, &global_pair, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

    long long best_global_row = -1;
    if (rank == global_pair.rank) {
        best_global_row = local_best_idx;
    }
    MPI_Bcast(&best_global_row, 1, MPI_LONG_LONG, global_pair.rank, MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - t0;

    if (rank == 0) {
        int omp_threads = 1;
        #pragma omp parallel
        {
            #pragma omp single
            omp_threads = omp_get_num_threads();
        }
        std::cout << "MPI_Ranks=" << size
                  << " OMP_Threads=" << omp_threads
                  << " Rows=" << total_rows
                  << " Cols=" << n_cols
                  << " BestRow=" << best_global_row
                  << " MinDist=" << global_pair.val
                  << " ElapsedSec=" << elapsed << "\n";
    }

    MPI_Finalize();
    return 0;
}