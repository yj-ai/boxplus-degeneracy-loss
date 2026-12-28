/*
 * FER simulator: the decoding and the evaluation of simulateFER.cpp of the original repository (same stabilizerCodes,
 * fileReader and helpers, unmodified), with the code parameters taken from the command line and with the counts of
 * flagged (syndrome not matched) and unflagged (syndrome matched, logical error) failures in the output.
 *
 *   sim_deg <n> <k> <m> <iters> <eps0> <codeType: toric|GB|HGP> <trained: 1|0> [helpers options: -e N -w N -r start step stop | eps ...]
 *
 * Paths (as in the original): ./PCMs/<code>_<n>_<k>/... and ./training_results/<code>_<n>_<k>_<m>/weight_{cn,vn,llr}.txt
 * relative to the current working directory: run it inside a directory that holds a PCMs symlink and the weights.
 */
#include "stabilizerCodes.h"
#include "helpers.h"
#include <iostream>
#include <omp.h>
#include <string>

int main(int argc, char *argv[]) {
    if (argc < 8) {
        std::cout << "usage: " << argv[0] << " <n> <k> <m> <iters> <eps0> <toric|GB|HGP> <trained 1|0> [-e maxFE] [-w maxWords] [-r start step stop] [eps ...]\n";
        return 1;
    }
    unsigned n = std::stoul(argv[1]), k = std::stoul(argv[2]), m = std::stoul(argv[3]);
    int decIterNum = std::stoi(argv[4]);
    double ep0 = std::stod(argv[5]);
    std::string ct(argv[6]);
    stabilizerCodesType codeType = ct == "toric" ? stabilizerCodesType::toric
                                 : ct == "HGP" ? stabilizerCodesType::HypergraphProduct
                                               : stabilizerCodesType::GeneralizedBicycle;
    bool trained = std::stoi(argv[7]) != 0;
    fileReader matrix_supplier(n, k, m, codeType, trained);
    matrix_supplier.check_symplectic();

    constexpr int default_max_frame_errors = 300;
    constexpr int default_max_decoded_words = 45000000;
    const std::vector<double> default_ep_list{0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01};
    // hand the remaining arguments to the original parser (it expects argv[0] = program name)
    const auto arguments = helpers::parse_arguments(argc - 7, argv + 7, default_ep_list, default_max_frame_errors, default_max_decoded_words);
    if (arguments.print_help) { helpers::print_help(argv[0]); return 0; }
    const std::vector<double> &ep_list = arguments.epsilons;
    const auto max_frame_errors = arguments.maximum_frame_errors;
    const auto max_decoded_words = arguments.maximum_decoded_words;

    std::cout << "% [[" << n << "," << k << "]], " << m << " checks, " << decIterNum << " iter, eps0 " << ep0 << (trained ? ", trained" : ", untrained") << "\n"
              << "% collect " << max_frame_errors << " frame errors or " << max_decoded_words << " decoded error patterns\n"
              << "% columns: eps FER flagged_rate unflagged_rate FE flagged unflagged total\n";
    for (double epsilon : ep_list) {
        double total_decoding = 0, failure = 0, flagged = 0, unflagged = 0;
#pragma omp parallel
        {
            while (failure <= max_frame_errors && total_decoding <= max_decoded_words) {
                stabilizerCodes code(n, k, m, codeType, matrix_supplier, trained);
                code.add_error_given_epsilon(epsilon);
                std::vector<bool> success = code.decode(decIterNum, ep0);
#pragma omp critical
                {
                    if (!success[1]) { failure += 1; if (!success[0]) flagged += 1; else unflagged += 1; }
                    total_decoding += 1;
                }
            }
        }
        std::cout << epsilon << " " << failure / total_decoding << " " << flagged / total_decoding << " " << unflagged / total_decoding
                  << " " << failure << " " << flagged << " " << unflagged << " " << total_decoding << std::endl;
    }
    return 0;
}
