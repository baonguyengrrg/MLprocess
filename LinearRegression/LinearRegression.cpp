#include <iostream>
#include <vector>
#include <cmath>
#include<stdexcept>
#include <fstream>
#include <sstream>
#include <string>

double compute_mse(const std::vector<double>&y_hat, const std::vector<double>&y_actual){
    if (y_hat.size() != y_actual.size()){
        throw std::logic_error("The number of predicted values must be equals to the number of actual values.");
    }
    if (y_hat.empty() || y_actual.empty()){
        throw std::invalid_argument("Vector must not be empty.");
    }
    double mse = 0.0;
    int m = y_hat.size();
    for (int i = 0; i < m; i++){
        mse += (y_hat[i]-y_actual[i]) * (y_hat[i]-y_actual[i]);
    }
    return mse/m;
}

void gradient_descent(const std::vector<std::vector<double>>& X,
                      const std::vector<double>& Y,
                      std::vector<double>& w,
                      double &b,
                      double lr){
    int n = X[0].size();
    int m = X.size();
    std::vector<double> dw(n, 0.0);
    double db = 0.0;
    for (int i = 0; i < m; i++){
        double y_hat = b;
        for (int j = 0; j < n; j++){
            y_hat += w[j] * X[i][j];
        }
        double err = y_hat - Y[i];
        for (int j = 0; j < n; j++){
            dw[j] += err * X[i][j];
        }
        db += err;
    }
    for (int j = 0; j < n; j++){
        w[j] -= lr * (2.0 / m) * dw[j];
    }
    b -= lr * db * (2.0 / m);
}

void load_california_housing(const std::string& filename,
                             std::vector<std::vector<double>>& X,
                             std::vector<double>& y) {
    std::ifstream in(filename);
    if (!in) {
        std::cerr << "Khong mo duoc file: " << filename << "\n";
        return;
    }

    std::string line;
    std::getline(in, line); // Bỏ dòng tiêu đề

    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> row;
        bool valid = true;

        for (int col = 0; col < 9; ++col) {
            if (!std::getline(ss, cell, ',') || cell.empty()) {
                valid = false;
                break;
            }
            try {
                row.push_back(std::stod(cell));
            } catch (...) {
                valid = false;
                break;
            }
        }

        if (valid && row.size() == 9) {
            y.push_back(row[8]); // Cột 9: median_house_value
            row.pop_back();      // Giữ lại 8 cột đầu làm X
            X.push_back(row);
        }
    }
    in.close();
}

void standardize(std::vector<std::vector<double>>& X) {
    if (X.empty()) return;
    size_t m = X.size();
    size_t n = X[0].size();

    for (size_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (size_t i = 0; i < m; ++i) sum += X[i][j];
        double mean = sum / m;

        double sq_sum = 0.0;
        for (size_t i = 0; i < m; ++i) {
            double diff = X[i][j] - mean;
            sq_sum += diff * diff;
        }
        double stddev = std::sqrt(sq_sum / m);

        if (stddev > 0.0) {
            for (size_t i = 0; i < m; ++i) {
                X[i][j] = (X[i][j] - mean) / stddev;
            }
        }
    }
}

void train(const std::vector<std::vector<double>>& X,
           const std::vector<double>& Y,
           std::vector<double>& w,
           double& b,
           double lr,
           int epochs){
    int m = X.size();
    int n = X[0].size();
    w.assign(n, 0.0);
    b = 0.0;
    std::vector<double> y_hat(m);
    for (int i = 0; i <epochs; i++){
        gradient_descent(X, Y, w, b, lr);
        for (size_t r = 0; r < m; r++){
            double pred = b;
            for (size_t c = 0; c < n; c++){
                pred += w[c] * X[r][c];
            }
            y_hat[r] = pred;
        }
        std::cout << "Epoch " << i << " | MSE: " << compute_mse(y_hat, Y) << "\n";

    }
}

int main() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;

    load_california_housing("housing.csv", X, y);
    if (X.empty()) return 1;

    std::cout << "Da doc thanh cong: " << X.size() << " dong du lieu.\n";

    // Chuẩn hóa X và scale y về đơn vị 100,000 USD
    standardize(X);
    for (double& val : y) val /= 100000.0;

    std::vector<double> w(X[0].size(), 0.0);
    double b = 0.0;

    // Train với lr = 0.05, 500 epochs
    train(X, y, w, b, 0.05, 500);

    std::cout << "\nKet qua sau khi train:\n";
    for (size_t j = 0; j < w.size(); j++) {
        std::cout << "w[" << j << "] = " << w[j] << "\n";
    }
    std::cout << "b = " << b << "\n";

    return 0;
}