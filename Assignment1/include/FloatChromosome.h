#pragma once

#include "GeneChromosome.h"

#include <memory>
#include <random>
#include <string>
#include <vector>


class FloatChromosome : public GeneChromosome<double> {
public:
    FloatChromosome() = default;     

    FloatChromosome(std::vector<double> genes, double lower, double upper);

    static FloatChromosome random(std::size_t length, double lower,
                                  double upper, std::mt19937& rng);

    double lowerBound() const { return lower_; }
    double upperBound() const { return upper_; }


    void clamp();

    bool isValid() const override;

    std::unique_ptr<Chromosome> clone() const override;

    std::string toString() const;

private:
    double lower_ = 0.0;
    double upper_ = 1.0;
};
