import numpy as np


class Tensor:
    
    def __init__(self, data, requires_grad=False, dtype=np.float32):
        self.data = np.array(data, dtype=dtype)
        self.requires_grad = requires_grad
        self.grad = None

        # Autograd
        self._prev = ()
        self._op = None
        self._backward = lambda: None


    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def __repr__(self):
        return (
            f"Tensor(data={self.data}, shape={self.shape}, "
            f"dtype={self.dtype}, requires_grad={self.requires_grad})"
        )



    def _create_result(self, result, other=None, op=None):
        if other is not None and not isinstance(other, Tensor):
            other = Tensor(other)

        requires_grad = (
            self.requires_grad
            or (other.requires_grad if other is not None else False)
        )

        out = Tensor(
            result,
            requires_grad=requires_grad,
            dtype=np.asarray(result).dtype
        )

        if requires_grad:
            out._prev = (self, other) if other is not None else (self,)
            out._op = op

        return out



    def __add__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        result = self.data + other_data
        return self._create_result(result, other, "add")


    def __sub__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        result = self.data - other_data
        return self._create_result(result, other, "sub")


    def __mul__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        result = self.data * other_data
        return self._create_result(result, other, "mul")


    def __truediv__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        result = self.data / other_data
        return self._create_result(result, other, "div")

        
    def __neg__(self):
        result = -self.data
        return self._create_result(result, op="neg")


    def __pow__(self, power):
        power_data = power.data if isinstance(power, Tensor) else power
        result = self.data ** power_data
        return self._create_result(result, power, "pow")

    def __radd__(self, other):
        return self.__add__(other)


    def __rmul__(self, other):
        return self.__mul__(other)

    def __rsub__(self, other):
        return Tensor(other).__sub__(self)

    def __rtruediv__(self, other):
        return Tensor(other).__truediv__(self)

    def __matmul__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        result = self.data @ other_data
        return self._create_result(result, other, "matmul")


    def sum(self, axis=None, keepdims=False):
        result = np.sum(self.data, axis=axis, keepdims=keepdims)
        return self._create_result(result, op="sum")


    def mean(self, axis=None, keepdims=False):
        result = np.mean(self.data, axis=axis, keepdims=keepdims)
        return self._create_result(result, op="mean")


    def backward(self):
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a tensor "
                "that does not require gradients."
            )

        topo = []
        visited = set()

        def build_topo(tensor):
            if tensor in visited:
                return

            visited.add(tensor)

            for parent in tensor._prev:
                build_topo(parent)

            topo.append(tensor)

        build_topo(self)

        if self.data.size != 1:
            raise RuntimeError(
                "backward() currently requires a scalar output."
            )

        self.grad = np.ones_like(self.data)

        for tensor in reversed(topo):
            tensor._backward()



if __name__ == "__main__":
    x = Tensor([1, 2, 3])
    y = Tensor([1, 2, 3], dtype=np.float64)
    z = Tensor([1, 2, 3], requires_grad=True, dtype=np.float32)

    print(x.dtype)  # float32
    print(y.dtype)  # float64
    print(z.dtype)  # float32          
 