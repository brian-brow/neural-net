#ifndef MNIST_H
#define MNIST_H

#include <string>
#include <vector>
#include "math/Tensor.h"

// One MNIST split, already in the shapes the network wants.
struct MnistSet {
  std::vector<Tensor> images;   // each 784 x 1, pixels scaled to [0, 1]
  std::vector<Tensor> targets;  // each 10 x 1, one-hot  <- this is y
  std::vector<int> labels;      // the digit itself, 0-9, for printing

  int size() const {return static_cast<int>(labels.size());}
};

// limit = 0 loads the whole file. All 60k training images cost roughly 190 MB
// as floats, so pass a small limit while debugging.
// Throws std::runtime_error if a file is missing or malformed.
MnistSet loadMnist(const std::string& imagePath,
                   const std::string& labelPath,
                   int limit = 0);

// Prints a digit as ASCII, for checking that a load actually worked.
void printDigit(const Tensor& image, int label);

#endif
