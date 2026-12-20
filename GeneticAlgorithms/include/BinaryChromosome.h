#pragma once

#include "GeneChromosome.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

class BinaryChromosome : public GeneChromosome<std::uint8_t> {
public:
    BinaryChromosome() = default;
    explicit BinaryChromosome(std::vector<std::uint8_t> bits);

    static BinaryChromosome random(std::size_t length, std::mt19937& rng);

    std::uint32_t decodeUnsigned(std::size_t start, std::size_t bits) const;

    void encodeUnsigned(std::size_t start, std::size_t bits,
                        std::uint32_t value);

    void flip(std::size_t index);

    bool isValid() const override;

    std::unique_ptr<Chromosome> clone() const override;

    std::string toString() const;
};
