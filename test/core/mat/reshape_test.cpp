#include "cvh.h"
#include "gtest/gtest.h"

using namespace cvh;

TEST(MatReshapeTest, reshape_success_shares_storage_and_preserves_total)
{
    Mat src({2, 3}, CV_32F);
    src = 2.0f;

    Mat reshaped = src.reshape({3, 2});
    ASSERT_EQ(reshaped.total(), src.total());
    ASSERT_EQ(reshaped.data, src.data);

    float* reshaped_data = reinterpret_cast<float*>(reshaped.data);
    reshaped_data[5] = 11.0f;
    EXPECT_FLOAT_EQ(reinterpret_cast<float*>(src.data)[5], 11.0f);
}

TEST(MatReshapeTest, reshape_owns_the_allocation_but_drops_the_old_sampling_grid)
{
    Mat view;
    {
        Mat owner({5, 6}, CV_8UC3);
        Mat roi = owner.rowRange(1, 4);
        ASSERT_TRUE(roi.extrInfo);
        roi.setTo(Scalar::all(91));
        view = roi.reshape({2, 3, 3});
        EXPECT_EQ(view.u, owner.u);
        EXPECT_EQ(view.data, roi.data);
        EXPECT_EQ(view.type(), CV_8UC3);
        EXPECT_EQ(view.step(0), 27u);
        EXPECT_EQ(view.step(1), 9u);
        EXPECT_EQ(view.step(2), 3u);
        EXPECT_FALSE(view.extrInfo);
        EXPECT_TRUE(roi.extrInfo);
        EXPECT_THROW(owner.colRange(1, 4).reshape({3, 5}), Exception);
    }
    ASSERT_TRUE(view.isContinuous());
    EXPECT_EQ(view.data[53], 91);
    uchar external[12] = {};
    Mat borrowed({2, 6}, CV_8UC1, external);
    Mat column = borrowed.reshape({12, 1});
    EXPECT_EQ(column.u, nullptr);
    column.at<uchar>(11, 0) = 17;
    EXPECT_EQ(external[11], 17);
}

TEST(MatReshapeTest, reshape_total_mismatch_throws)
{
    Mat src({2, 3}, CV_32F);
    EXPECT_THROW((void)src.reshape({5}), Exception);
}
