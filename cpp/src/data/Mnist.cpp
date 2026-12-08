#include "data/Mnist.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

const int IMAGE_MAGIC = 2051;  // 0x00000803
const int LABEL_MAGIC = 2049;  // 0x00000801
const int PIXELS      = 784;   // 28 * 28
const int CLASSES     = 10;

// IDX headers are big-endian. Assembling the value from individual bytes works
// regardless of the host's byte order, so there is no swap to get backwards.
std::uint32_t readU32(std::ifstream& file)
{
  unsigned char b[4];
  file.read(reinterpret_cast<char*>(b), 4);

  if (!file) {
    throw std::runtime_error("unexpected end of file reading header");
  }

  return (static_cast<std::uint32_t>(b[0]) << 24) |
         (static_cast<std::uint32_t>(b[1]) << 16) |
         (static_cast<std::uint32_t>(b[2]) << 8)  |
          static_cast<std::uint32_t>(b[3]);
}

std::ifstream open(const std::string& path)
{
  std::ifstream file(path, std::ios::binary);

  if (!file) {
    throw std::runtime_error("could not open " + path +
                             " (run scripts/fetch-mnist.sh)");
  }

  return file;
}

}  // namespace


MnistSet loadMnist(const std::string& imagePath, const std::string& labelPath, int limit)
{
  std::ifstream images = open(imagePath);
  std::ifstream labels = open(labelPath);

  if (static_cast<int>(readU32(images)) != IMAGE_MAGIC) {
    throw std::runtime_error(imagePath + " is not an IDX image file");
  }
  if (static_cast<int>(readU32(labels)) != LABEL_MAGIC) {
    throw std::runtime_error(labelPath + " is not an IDX label file");
  }

  int imageCount = static_cast<int>(readU32(images));
  int labelCount = static_cast<int>(readU32(labels));
  int rows = static_cast<int>(readU32(images));
  int cols = static_cast<int>(readU32(images));

  if (imageCount != labelCount) {
    throw std::runtime_error("image/label count mismatch");
  }
  if (rows * cols != PIXELS) {
    throw std::runtime_error("expected 28x28 images");
  }

  int count = (limit > 0 && limit < imageCount) ? limit : imageCount;

  MnistSet set;
  set.images.reserve(count);
  set.targets.reserve(count);
  set.labels.reserve(count);

  std::vector<unsigned char> pixels(PIXELS);

  for (int n = 0; n < count; n++) {
    images.read(reinterpret_cast<char*>(pixels.data()), PIXELS);

    unsigned char label = 0;
    labels.read(reinterpret_cast<char*>(&label), 1);

    if (!images || !labels) {
      throw std::runtime_error("unexpected end of file at image " + std::to_string(n));
    }
    if (label >= CLASSES) {
      throw std::runtime_error("label out of range at image " + std::to_string(n));
    }

    // One sample of a batch, scaled to [0, 1] so it matches the visualizer's range.
    Tensor image{{1, PIXELS}};
    for (int i = 0; i < PIXELS; i++) {
      image.setAt({0, i}, pixels[i] / 255.0f);
    }

    // One-hot: 1 in the column matching the digit, 0 everywhere else.
    Tensor target{{1, CLASSES}};
    target.setAt({0, label}, 1.0f);

    set.images.push_back(std::move(image));
    set.targets.push_back(std::move(target));
    set.labels.push_back(label);
  }

  return set;
}


void printDigit(const Tensor& image, int label)
{
  const char* ramp = " .:-=+*#%@";

  std::cout << "label: " << label << '\n';

  for (int r = 0; r < 28; r++) {
    for (int c = 0; c < 28; c++) {
      float v = image.at({0, r * 28 + c});
      int shade = static_cast<int>(v * 9.0f + 0.5f);
      std::cout << ramp[shade] << ramp[shade];
    }
    std::cout << '\n';
  }
}
