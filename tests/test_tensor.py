
import unittest
import numpy as np
from minidl.tensor import Tensor


class TestTensor(unittest.TestCase):

    def test_tensor_shape(self):
        x = Tensor([1, 2, 3])
        self.assertEqual(x.shape, (3,))

    def test_initial_grad(self):
        x = Tensor([1, 2, 3])
        self.assertIsNone(x.grad)

    def test_scalar_shape(self):
        x = Tensor(5)
        self.assertEqual(x.shape, ())

    def test_matrix_shape(self):
        x = Tensor([[1, 2, 3], [2, 3, 4]])
        self.assertEqual(x.shape, (2, 3))

    def test_default_dtype(self):
        x = Tensor([1, 2, 3])
        self.assertEqual(x.dtype, np.float32)

    def test_custom_dtype(self):
        x = Tensor([1, 2, 3], dtype=np.float64)
        self.assertEqual(x.dtype, np.float64)

    def test_requires_grad(self):
        x = Tensor([1, 2, 3], requires_grad=True)
        self.assertTrue(x.requires_grad)

    def test_default_requires_grad(self):
        x = Tensor([1, 2, 3])
        self.assertFalse(x.requires_grad)

    def test_tensor_data(self):
        x = Tensor([1, 2, 3])
        np.testing.assert_array_equal(
            x.data, np.array([1, 2, 3], dtype=np.float32)
        )

    def test_data_is_numpy_array(self):
        x = Tensor([1, 2, 3])
        self.assertIsInstance(x.data, np.ndarray)

    def test_empty_tensor(self):
        x = Tensor([])
        self.assertEqual(x.shape, (0,))

    def test_tensor_repr(self):
        x = Tensor([1, 2], requires_grad=True)
        representation = repr(x)

        self.assertIn("Tensor(", representation)
        self.assertIn("float32", representation)
        self.assertIn("requires_grad=True", representation)
    
    def test_add_two_tensors(self):
        a = Tensor([1, 2, 3])
        b = Tensor([4, 5, 6])

        result = a + b

        self.assertIsInstance(result, Tensor)
        np.testing.assert_array_equal(
            result.data, [5, 7, 9]
        )

    def test_add_scalar(self):
        a = Tensor([1, 2, 3])

        result = a + 10

        np.testing.assert_array_equal(
            result.data, [11, 12, 13]
        )

    def test_add_broadcasting(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        b = Tensor([10, 20, 30])

        result = a + b

        np.testing.assert_array_equal(
            result.data,
            [[11, 22, 33], [14, 25, 36]]
        )
        self.assertEqual(result.shape, (2, 3))

    def test_add_preserves_dtype(self):
        a = Tensor([1, 2, 3], dtype=np.float64)
        b = Tensor([4, 5, 6], dtype=np.float64)

        result = a + b

        self.assertEqual(result.dtype, np.float64)

    def test_add_does_not_modify_inputs(self):
        a = Tensor([1, 2, 3])
        b = Tensor([4, 5, 6])

        result = a + b

        np.testing.assert_array_equal(a.data, [1, 2, 3])
        np.testing.assert_array_equal(b.data, [4, 5, 6])
        np.testing.assert_array_equal(result.data, [5, 7, 9])

    def test_add_incompatible_shapes(self):
        a = Tensor([1, 2, 3])
        b = Tensor([1, 2])

        with self.assertRaises(ValueError):
            _ = a + b

    def test_subtraction(self):
        a = Tensor([5, 6, 7])
        b = Tensor([1, 2, 3])

        result = a - b

        np.testing.assert_array_equal(
            result.data, [4, 4, 4]
        )

    def test_multiplication(self):
        a = Tensor([1, 2, 3])
        b = Tensor([4, 5, 6])

        result = a * b

        np.testing.assert_array_equal(
            result.data, [4, 10, 18]
        )

    def test_division(self):
        a = Tensor([10, 20, 30])
        b = Tensor([2, 4, 5])

        result = a / b

        np.testing.assert_allclose(
            result.data, [5, 5, 6]
        )

    def test_negation(self):
        a = Tensor([1, -2, 3])

        result = -a

        np.testing.assert_array_equal(
            result.data, [-1, 2, -3]
        )

    def test_power(self):
        a = Tensor([2, 3, 4])

        result = a ** 2

        np.testing.assert_array_equal(
            result.data, [4, 9, 16]
        )

    def test_multiplication_broadcasting(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        b = Tensor([2, 3, 4])

        result = a * b

        np.testing.assert_array_equal(
            result.data,
            [[2, 6, 12], [8, 15, 24]]
        )


    def test_reverse_addition(self):
        a = Tensor([1, 2, 3])

        result = 10 + a

        np.testing.assert_array_equal(
            result.data, [11, 12, 13]
        )

    def test_reverse_subtraction(self):
        a = Tensor([1, 2, 3])

        result = 10 - a

        np.testing.assert_array_equal(
            result.data, [9, 8, 7]
        )

    def test_reverse_multiplication(self):
        a = Tensor([1, 2, 3])

        result = 10 * a

        np.testing.assert_array_equal(
            result.data, [10, 20, 30]
        )

    def test_reverse_division(self):
        a = Tensor([1, 2, 3])

        result = 12 / a

        np.testing.assert_allclose(
            result.data, [12, 6, 4]
        )

    def test_scalar_broadcasting(self):
        a = Tensor([1, 2, 3])

        np.testing.assert_array_equal(
            (a + 5).data, [6, 7, 8]
        )
        np.testing.assert_array_equal(
            (a * 2).data, [2, 4, 6]
        )
        np.testing.assert_array_equal(
            (10 - a).data, [9, 8, 7]
        )
        np.testing.assert_allclose(
            (12 / a).data, [12, 6, 4]
        )

    def test_vector_matrix_broadcasting(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        b = Tensor([10, 20, 30])

        result = a + b

        np.testing.assert_array_equal(
            result.data,
            [[11, 22, 33], [14, 25, 36]]
        )
        self.assertEqual(result.shape, (2, 3))

    def test_column_broadcasting(self):
        a = Tensor([[1], [2]])
        b = Tensor([10, 20, 30])

        result = a + b

        np.testing.assert_array_equal(
            result.data,
            [[11, 21, 31], [12, 22, 32]]
        )

    def test_reverse_operators(self):
        a = Tensor([1, 2, 3])

        np.testing.assert_array_equal(
            (5 + a).data, [6, 7, 8]
        )
        np.testing.assert_array_equal(
            (5 - a).data, [4, 3, 2]
        )
        np.testing.assert_array_equal(
            (5 * a).data, [5, 10, 15]
        )
        np.testing.assert_allclose(
            (6 / a).data, [6, 3, 2]
        )

    def test_incompatible_broadcast_shapes(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        b = Tensor([10, 20])

        with self.assertRaises(ValueError):
            _ = a + b

    def test_broadcasting_does_not_modify_inputs(self):
        a = Tensor([[1], [2]])
        b = Tensor([10, 20, 30])

        _ = a + b

        np.testing.assert_array_equal(a.data, [[1], [2]])
        np.testing.assert_array_equal(b.data, [10, 20, 30])

    
    def test_vector_dot_product(self):
        a = Tensor([1, 2, 3])
        b = Tensor([4, 5, 6])

        result = a @ b

        self.assertEqual(result.shape, ())
        self.assertAlmostEqual(result.data.item(), 32)

    def test_matrix_vector_multiplication(self):
        a = Tensor([[1, 2, 3],
                    [4, 5, 6]])
        b = Tensor([1, 2, 3])

        result = a @ b

        np.testing.assert_array_equal(
            result.data, [14, 32]
        )
        self.assertEqual(result.shape, (2,))

    def test_vector_matrix_multiplication(self):
        a = Tensor([1, 2, 3])
        b = Tensor([[1, 2],
                    [3, 4],
                    [5, 6]])

        result = a @ b

        np.testing.assert_array_equal(
            result.data, [22, 28]
        )
        self.assertEqual(result.shape, (2,))

    def test_matrix_matrix_multiplication(self):
        a = Tensor([[1, 2],
                    [3, 4]])
        b = Tensor([[5, 6],
                    [7, 8]])

        result = a @ b

        np.testing.assert_array_equal(
            result.data,
            [[19, 22], [43, 50]]
        )
        self.assertEqual(result.shape, (2, 2))

    def test_matmul_incompatible_shapes(self):
        a = Tensor(np.ones((2, 3)))
        b = Tensor(np.ones((4, 2)))

        with self.assertRaises(ValueError):
            _ = a @ b

    def test_matmul_preserves_dtype(self):
        a = Tensor([[1, 2]], dtype=np.float64)
        b = Tensor([[3], [4]], dtype=np.float64)

        result = a @ b

        self.assertEqual(result.dtype, np.float64)

    
    def test_sum_all(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.sum()

        self.assertEqual(result.shape, ())
        self.assertAlmostEqual(result.data.item(), 21)

    def test_sum_axis_zero(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.sum(axis=0)

        np.testing.assert_array_equal(
            result.data, [5, 7, 9]
        )
        self.assertEqual(result.shape, (3,))

    def test_sum_axis_one(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.sum(axis=1)

        np.testing.assert_array_equal(
            result.data, [6, 15]
        )
        self.assertEqual(result.shape, (2,))

    def test_sum_keepdims(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.sum(axis=1, keepdims=True)

        np.testing.assert_array_equal(
            result.data, [[6], [15]]
        )
        self.assertEqual(result.shape, (2, 1))

    def test_mean_all(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.mean()

        self.assertEqual(result.shape, ())
        self.assertAlmostEqual(result.data.item(), 3.5)

    def test_mean_axis_zero(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.mean(axis=0)

        np.testing.assert_array_equal(
            result.data, [2.5, 3.5, 4.5]
        )
        self.assertEqual(result.shape, (3,))

    def test_mean_axis_one(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.mean(axis=1)

        np.testing.assert_array_equal(
            result.data, [2, 5]
        )
        self.assertEqual(result.shape, (2,))

    def test_mean_keepdims(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        result = a.mean(axis=1, keepdims=True)

        np.testing.assert_array_equal(
            result.data, [[2], [5]]
        )
        self.assertEqual(result.shape, (2, 1))

    def test_reduction_invalid_axis(self):
        a = Tensor([[1, 2], [3, 4]])

        with self.assertRaises(np.exceptions.AxisError):
            _ = a.sum(axis=2)




    def test_computational_graph_add(self):
        a = Tensor(2.0, requires_grad=True)
        b = Tensor(3.0, requires_grad=True)

        c = a + b

        self.assertEqual(c._op, "add")
        self.assertEqual(c._prev, (a, b))
        self.assertTrue(c.requires_grad)

    def test_computational_graph_scalar(self):
        a = Tensor(2.0, requires_grad=True)

        b = a * 3

        self.assertEqual(b._op, "mul")
        self.assertEqual(len(b._prev), 2)
        self.assertIs(b._prev[0], a)
        self.assertEqual(b._prev[1].data.item(), 3)
        self.assertFalse(b._prev[1].requires_grad)

    def test_computational_graph_chained(self):
        a = Tensor(2.0, requires_grad=True)
        b = Tensor(3.0, requires_grad=True)

        c = a * b
        d = c + a

        self.assertEqual(c._prev, (a, b))
        self.assertEqual(d._prev, (c, a))
        self.assertAlmostEqual(d.data.item(), 8.0)

    def test_no_graph_when_grad_not_required(self):
        a = Tensor(2.0)
        b = Tensor(3.0)

        c = a + b

        self.assertFalse(c.requires_grad)
        self.assertEqual(c._prev, ())
        self.assertIsNone(c._op)

    def test_unary_graph(self):
        a = Tensor(2.0, requires_grad=True)

        b = -a

        self.assertEqual(b._op, "neg")
        self.assertEqual(b._prev, (a,))
        self.assertTrue(b.requires_grad)

    def test_graph_reverse_subtraction(self):
        a = Tensor(2.0, requires_grad=True)
        b = 10 - a

        self.assertEqual(b._op, "sub")
        self.assertEqual(b.data.item(), 8)
        self.assertEqual(b._prev[0].data.item(), 10)
        self.assertIs(b._prev[1], a)

    def test_backward_topological_order(self):
        a = Tensor(2.0, requires_grad=True)
        b = Tensor(3.0, requires_grad=True)

        c = a * b
        d = c + a

        execution_order = []

        for name, tensor in [
            ("a", a), ("b", b), ("c", c), ("d", d)
        ]:
            tensor._backward = (
                lambda name=name: execution_order.append(name)
            )

        d.backward()

        self.assertEqual(execution_order[0], "d")
        self.assertLess(
            execution_order.index("c"),
            execution_order.index("a")
        )
        self.assertEqual(len(execution_order), 4)
        np.testing.assert_array_equal(
            d.grad, np.array(1.0, dtype=np.float32)
        )


if __name__ == "__main__":
    unittest.main()