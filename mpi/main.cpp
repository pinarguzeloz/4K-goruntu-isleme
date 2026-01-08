#include <opencv2/opencv.hpp>
#include <mpi.h>
#include <iostream>

using namespace cv;
using namespace std;

int main(int argc,char** argv){
    MPI_Init(&argc,&argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    Mat input;
    int rows,cols;

    if(rank==0){
        input=imread("../image/input.png",IMREAD_GRAYSCALE);
        rows=input.rows; cols=input.cols;
    }

    MPI_Bcast(&rows,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&cols,1,MPI_INT,0,MPI_COMM_WORLD);

    int local_rows=rows/size;
    Mat local(local_rows,cols,CV_8UC1);

    MPI_Scatter(input.data,local_rows*cols,MPI_UNSIGNED_CHAR,
                local.data,local_rows*cols,MPI_UNSIGNED_CHAR,
                0,MPI_COMM_WORLD);

    float kernel[5][5]={{1,1,1,1,1},{1,2,2,2,1},{1,2,4,2,1},{1,2,2,2,1},{1,1,1,1,1}};
    Mat local_out=local.clone();

    double start=MPI_Wtime();
    for(int y=2;y<local_rows-2;y++)
        for(int x=2;x<cols-2;x++){
            float sum=0;
            for(int ky=-2;ky<=2;ky++)
                for(int kx=-2;kx<=2;kx++)
                    sum+=local.at<uchar>(y+ky,x+kx)*kernel[ky+2][kx+2];
            local_out.at<uchar>(y,x)=saturate_cast<uchar>(sum/36.0);
        }
    double end=MPI_Wtime();

    double local_time=end-start, max_time;
    MPI_Reduce(&local_time,&max_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    Mat output;
    if(rank==0) output.create(rows,cols,CV_8UC1);

    MPI_Gather(local_out.data,local_rows*cols,MPI_UNSIGNED_CHAR,
               output.data,local_rows*cols,MPI_UNSIGNED_CHAR,
               0,MPI_COMM_WORLD);

    if(rank==0){
        cout<<"MPI süre: "<<max_time*1000<<" ms\n";
        imwrite("output_mpi.png",output);
    }

    MPI_Finalize();
}
