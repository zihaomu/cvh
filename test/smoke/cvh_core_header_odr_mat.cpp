#include <cvh/core/mat.h>

void cvh_consume_expression(cvh::Mat& value, const cvh::MatExpr& expression)
{
    value += expression;
}
