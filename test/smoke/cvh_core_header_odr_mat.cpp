#include <cvh/core/mat.h>

bool cvh_consume_expression(cvh::Mat& value, const cvh::MatExpr& expression)
{
    value += expression;

    // Qualified calls require the inline base definitions in this file.
    const auto* op = expression.op;
    if (op->MatOp::type(expression) != value.type() ||
        op->MatOp::elementWise(expression))
        return false;

    cvh::MatExpr result;
    const auto first = [&]() { return cvh::Mat(result).at<float>(0, 0); };
    op->MatOp::add(expression, expression, result);
    if (first() != 10.0f)
        return false;
    op->MatOp::subtract(expression, expression, result);
    if (first() != 0.0f)
        return false;
    op->MatOp::multiply(expression, expression, result);
    if (first() != 25.0f)
        return false;
    op->MatOp::divide(expression, expression, result);
    return first() == 1.0f;
}
