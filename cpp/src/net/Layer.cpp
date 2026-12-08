#include "net/Layer.h"


Layer::Layer(int in, int out, Activation activation)
  : W({in, out}), dW({in, out}), b({1, out}), db({1, out}),
    ak({1, in}), z({1, out}), aj({1, out})
{
  this->activation = activation;
  W.randomize();
}


void Layer::setWeights(const Tensor& w)
{
  assert(w.getDims() == W.getDims());
  this->W = w;
}


void Layer::setBias(const Tensor& _b)
{
  assert(_b.getDims() == b.getDims());
  this->b = _b;
}


void Layer::forward(const Tensor& input)
{
  this->ak = input;
  this->z = TensorOps::matmul(input, W) + b;
  if (activation == Activation::ReLU) {
    this->aj = TensorOps::ReLU(this->z);
  } else {
    this->aj = TensorOps::softmax(this->z, z.getNDims() - 1);
  }
}


Tensor Layer::backward(const Tensor& gradOutput)
{
  Tensor errOutput(gradOutput.getDims());
  if (activation == Activation::ReLU) {
    errOutput = gradOutput * TensorOps::ReLUPrime(z);
  } else {
    errOutput = gradOutput;
  }
  this->db = db + errOutput;
  this->dW = dW + TensorOps::matmul(ak.transpose(), errOutput);
  return TensorOps::matmul(errOutput, W.transpose());
}


void Layer::applyGradients(float learningRate, int count)
{
  assert(count > 0);

  float scale = learningRate / count;

  W = W - dW * scale;
  b = b - db * scale;
}


void Layer::zeroGradients()
{
  dW.zero();
  db.zero();
}
