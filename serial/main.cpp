#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;

int main() {
    Mat input = imread("../image/input.png");
    if (input.empty()) {
        cout << "Görüntü yüklenemedi\n";
        return -1;
    }

    auto start = chrono::high_resolution_clock::now();

    // PREPROCESS
    Mat gray(input.rows, input.cols, CV_8UC1);
    for(int y=0;y<input.rows;y++)
        for(int x=0;x<input.cols;x++){
            Vec3b p = input.at<Vec3b>(y,x);
            gray.at<uchar>(y,x)=0.299*p[2]+0.587*p[1]+0.114*p[0];
        }

    // PROCESS
    float kernel[5][5]={{1,1,1,1,1},{1,2,2,2,1},{1,2,4,2,1},{1,2,2,2,1},{1,1,1,1,1}};
    Mat conv=gray.clone();

    for(int y=2;y<gray.rows-2;y++)
        for(int x=2;x<gray.cols-2;x++){
            float sum=0;
            for(int ky=-2;ky<=2;ky++)
                for(int kx=-2;kx<=2;kx++)
                    sum+=gray.at<uchar>(y+ky,x+kx)*kernel[ky+2][kx+2];
            conv.at<uchar>(y,x)=saturate_cast<uchar>(sum/36.0);
        }

    // POSTPROCESS
    Mat out=conv.clone();
    for(int y=0;y<conv.rows;y++)
        for(int x=0;x<conv.cols;x++)
            out.at<uchar>(y,x)=conv.at<uchar>(y,x)>128?255:0;

    auto end = chrono::high_resolution_clock::now();
    cout<<"Seri süre: "<<chrono::duration<double,milli>(end-start).count()<<" ms\n";

    imwrite("output_serial.png",out);
}
