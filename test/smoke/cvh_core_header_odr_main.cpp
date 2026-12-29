#include "cvh.h"

#include <cmath>
#include <cstdlib>
#include <optional>

float cvh_core_header_odr_peer();
cvh::MatExpr cvh_peer_sum(const cvh::Mat& a, const cvh::Mat& b);
bool cvh_consume_expression(cvh::Mat& value, const cvh::MatExpr& expression);

namespace {

// Constructed before the first expression. Its operation must still be
// available when static objects are destroyed, after main returns.
struct SavedExpression
{
    std::optional<cvh::MatExpr> sum;
    ~SavedExpression()
    {
        cvh::Mat result = sum.value();
        if (result.at<float>(0, 0) != 5.0f)
            std::abort();
    }
} saved;

}  // namespace

int main()
{
    cvh::Mat a({2, 2}, CV_32F);
    cvh::Mat b({2, 2}, CV_32F);
    a = 2.0f;
    b = 3.0f;

    cvh::Mat sum;
    cvh::add(a, b, sum);
    cvh::Mat transposed = cvh::transpose(sum);
    cvh::Mat product = cvh::gemm(a, b);
    const cvh::MatExpr peer_sum = cvh_peer_sum(a, b);
    const cvh::MatExpr local_sum = a + b;
    cvh::Mat expression = peer_sum;
    saved.sum = peer_sum;
    if (!cvh_consume_expression(sum, peer_sum))
        return 1;

    const float sum_value = reinterpret_cast<const float*>(transposed.data)[0];
    const float gemm_value = reinterpret_cast<const float*>(product.data)[0];
    const float expr_value = reinterpret_cast<const float*>(expression.data)[0];
    const float peer_value = cvh_core_header_odr_peer();

    return peer_sum.op == local_sum.op &&
                   sum.at<float>(0, 0) == 10.0f &&
                   std::fabs(sum_value - 5.0f) < 1e-6f &&
                   std::fabs(gemm_value - 12.0f) < 1e-6f &&
                   std::fabs(expr_value - 5.0f) < 1e-6f &&
                   std::fabs(peer_value - 4.0f) < 1e-6f
               ? 0
               : 1;
}
