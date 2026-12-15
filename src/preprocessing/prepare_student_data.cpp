


#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

using Row = std::vector<std::string>;
using Dataset = std::vector<Row>;

// ------------------------------------------------------------
// CSV utilities
// ------------------------------------------------------------

std::string trim(const std::string& value) {
    const auto start = value.find_first_not_of(" \t\r\n");

    if (start == std::string::npos) {
        return "";
    }

    const auto end = value.find_last_not_of(" \t\r\n");

    return value.substr(start, end - start + 1);
}

Row parseCSVLine(const std::string& line, char delimiter = ';') {
    Row fields;
    std::string field;
    bool insideQuotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];

        if (ch == '"') {
            if (insideQuotes && i + 1 < line.size() &&
                line[i + 1] == '"') {
                field += '"';
                ++i;
            } else {
                insideQuotes = !insideQuotes;
            }
        } else if (ch == delimiter && !insideQuotes) {
            fields.push_back(trim(field));
            field.clear();
        } else {
            field += ch;
        }
    }

    fields.push_back(trim(field));

    return fields;
}

Dataset loadCSV(
    const std::string& filename,
    char delimiter = ';'
) {
    std::ifstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open file: " + filename
        );
    }

    Dataset data;
    std::string line;

    bool firstLine = true;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        Row row = parseCSVLine(line, delimiter);

        // Remove UTF-8 BOM from the first header field.
        if (firstLine && !row.empty()) {
            const std::string bom = "\xEF\xBB\xBF";

            if (row[0].compare(0, 3, bom) == 0) {
                row[0].erase(0, 3);
            }

            firstLine = false;
        }

        data.push_back(row);
    }

    if (data.size() < 2) {
        throw std::runtime_error(
            "CSV must contain a header and at least one data row."
        );
    }

    return data;
}

// ------------------------------------------------------------
// Numeric utilities
// ------------------------------------------------------------

bool isNumeric(const std::string& value) {
    if (value.empty()) {
        return false;
    }

    try {
        std::size_t processed = 0;

        std::stod(value, &processed);

        return processed == value.size();
    } catch (...) {
        return false;
    }
}

double toDouble(const std::string& value) {
    std::size_t processed = 0;

    double result = std::stod(value, &processed);

    if (processed != value.size() || !std::isfinite(result)) {
        throw std::runtime_error(
            "Invalid numeric value: " + value
        );
    }

    return result;
}

// ------------------------------------------------------------
// Dataset splitting
// ------------------------------------------------------------

struct DatasetSplit {
    Dataset train;
    Dataset validation;
    Dataset test;
};

DatasetSplit splitDataset(
    const Dataset& dataset,
    double trainRatio = 0.70,
    double validationRatio = 0.15,
    unsigned int seed = 42
) {
    if (trainRatio <= 0.0 ||
        validationRatio <= 0.0 ||
        trainRatio + validationRatio >= 1.0) {
        throw std::invalid_argument(
            "Invalid dataset split ratios."
        );
    }

    DatasetSplit split;

    std::vector<std::size_t> indices(
        dataset.size() - 1
    );

    std::iota(
        indices.begin(),
        indices.end(),
        1
    );

    std::mt19937 generator(seed);

    std::shuffle(
        indices.begin(),
        indices.end(),
        generator
    );

    const std::size_t total = indices.size();

    const std::size_t trainCount =
        static_cast<std::size_t>(
            total * trainRatio
        );

    const std::size_t validationCount =
        static_cast<std::size_t>(
            total * validationRatio
        );

    for (std::size_t i = 0; i < indices.size(); ++i) {
        const Row& row = dataset[indices[i]];

        if (i < trainCount) {
            split.train.push_back(row);
        } else if (i < trainCount + validationCount) {
            split.validation.push_back(row);
        } else {
            split.test.push_back(row);
        }
    }

    return split;
}

// ------------------------------------------------------------
// Preprocessing feature structures
// ------------------------------------------------------------

struct NumericFeature {
    std::size_t column;
    double mean = 0.0;
    double standardDeviation = 1.0;
};

struct CategoricalFeature {
    std::size_t column;
    std::vector<std::string> categories;
};

// ------------------------------------------------------------
// Preprocessor
// ------------------------------------------------------------

class Preprocessor {
private:
    std::vector<std::string> headers;

    std::vector<NumericFeature> numericFeatures;

    std::vector<CategoricalFeature> categoricalFeatures;

    std::vector<std::string> outputHeaders;

    std::size_t targetColumn = 0;

    bool fitted = false;

public:

    // --------------------------------------------------------
    // Fit: learn preprocessing parameters from training data
    // --------------------------------------------------------

    void fit(
        const Dataset& train,
        const std::vector<std::string>& originalHeaders,
        std::size_t targetIndex,
        bool excludePreviousGrades = false
    ) {
        if (train.empty()) {
            throw std::runtime_error(
                "Training dataset is empty."
            );
        }

        headers = originalHeaders;
        targetColumn = targetIndex;

        numericFeatures.clear();
        categoricalFeatures.clear();
        outputHeaders.clear();

        for (std::size_t col = 0; col < headers.size(); ++col) {

            if (col == targetColumn) {
                continue;
            }

            if (excludePreviousGrades &&
                (headers[col] == "G1" ||
                 headers[col] == "G2")) {
                continue;
            }

            bool numeric = true;

            for (const Row& row : train) {
                if (col >= row.size()) {
                    throw std::runtime_error(
                        "Inconsistent CSV row size."
                    );
                }

                if (!isNumeric(row[col])) {
                    numeric = false;
                    break;
                }
            }

            if (numeric) {
                NumericFeature feature;
                feature.column = col;

                double sum = 0.0;

                for (const Row& row : train) {
                    sum += toDouble(row[col]);
                }

                feature.mean =
                    sum / static_cast<double>(train.size());

                double squaredDifferenceSum = 0.0;

                for (const Row& row : train) {
                    const double difference =
                        toDouble(row[col]) - feature.mean;

                    squaredDifferenceSum +=
                        difference * difference;
                }

                feature.standardDeviation =
                    std::sqrt(
                        squaredDifferenceSum /
                        static_cast<double>(train.size())
                    );

                if (feature.standardDeviation < 1e-12) {
                    feature.standardDeviation = 1.0;
                }

                numericFeatures.push_back(feature);

            } else {
                CategoricalFeature feature;
                feature.column = col;

                std::map<std::string, bool> uniqueCategories;

                for (const Row& row : train) {
                    uniqueCategories[row[col]] = true;
                }

                for (const auto& item : uniqueCategories) {
                    feature.categories.push_back(item.first);
                }

                categoricalFeatures.push_back(feature);
            }
        }

        // IMPORTANT:
        // Rebuild output headers in exactly the same order
        // as transform() generates output values.
        //
        // 1. Numerical features
        // 2. Categorical features

        outputHeaders.clear();

        for (const NumericFeature& feature : numericFeatures) {
            outputHeaders.push_back(
                headers[feature.column] + "__scaled"
            );
        }

        for (const CategoricalFeature& feature : categoricalFeatures) {
            for (const std::string& category : feature.categories) {
                outputHeaders.push_back(
                    headers[feature.column] + "__" + category
                );
            }
        }

        outputHeaders.push_back(headers[targetColumn]);

        fitted = true;
    }

    // --------------------------------------------------------
    // Transform: apply learned parameters to a dataset
    // --------------------------------------------------------

    Dataset transform(const Dataset& dataset) const {

        if (!fitted) {
            throw std::runtime_error(
                "Preprocessor must be fitted before transform."
            );
        }

        Dataset transformed;

        transformed.push_back(outputHeaders);

        for (const Row& row : dataset) {

            Row transformedRow;

            // 1. Numerical features first.

            for (const NumericFeature& feature : numericFeatures) {

                const double value =
                    toDouble(row[feature.column]);

                const double scaled =
                    (value - feature.mean) /
                    feature.standardDeviation;

                std::ostringstream output;

                output << std::fixed
                       << std::setprecision(8)
                       << scaled;

                transformedRow.push_back(output.str());
            }

            // 2. Categorical features second.

            for (const CategoricalFeature& feature :
                 categoricalFeatures) {

                const std::string& value =
                    row[feature.column];

                for (const std::string& category :
                     feature.categories) {

                    transformedRow.push_back(
                        value == category ? "1" : "0"
                    );
                }
            }

            // 3. Original target value.

            transformedRow.push_back(row[targetColumn]);

            transformed.push_back(transformedRow);
        }

        return transformed;
    }

    std::size_t getFeatureCount() const {
        return outputHeaders.size() - 1;
    }
};

// ------------------------------------------------------------
// Save processed CSV
// ------------------------------------------------------------

void saveCSV(
    const Dataset& dataset,
    const std::string& filename
) {
    std::ofstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not write file: " + filename
        );
    }

    for (const Row& row : dataset) {

        for (std::size_t i = 0; i < row.size(); ++i) {

            if (i > 0) {
                file << ',';
            }

            file << row[i];
        }

        file << '\n';
    }
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main(int argc, char* argv[]) {

    try {

        std::string inputFile = "data/raw/student-mat.csv";

        bool excludePreviousGrades = false;

        if (argc >= 2) {
            inputFile = argv[1];
        }

        if (argc >= 3 &&
            std::string(argv[2]) == "--exclude-grades") {
            excludePreviousGrades = true;
        }

        std::cout << "Loading dataset...\n";

        Dataset rawData = loadCSV(inputFile);

        const std::vector<std::string>& headers =
            rawData[0];

        std::cout << "Total records: "
                  << rawData.size() - 1
                  << '\n';

        std::cout << "Original columns: "
                  << headers.size()
                  << '\n';

        // Find target column G3.

        auto targetIterator = std::find(
            headers.begin(),
            headers.end(),
            "G3"
        );

        if (targetIterator == headers.end()) {
            throw std::runtime_error(
                "Target column G3 was not found."
            );
        }

        const std::size_t targetIndex =
            static_cast<std::size_t>(
                std::distance(headers.begin(), targetIterator)
            );

        // Separate features and target remain in the same rows.
        // The target is excluded from preprocessing and appended
        // unchanged after feature transformation.

        DatasetSplit split = splitDataset(rawData);

        std::cout << "\nDataset split:\n";

        std::cout << "Training: "
                  << split.train.size()
                  << '\n';

        std::cout << "Validation: "
                  << split.validation.size()
                  << '\n';

        std::cout << "Test: "
                  << split.test.size()
                  << '\n';

        // Fit only on training data.

        Preprocessor preprocessor;

        preprocessor.fit(
            split.train,
            headers,
            targetIndex,
            excludePreviousGrades
        );

        // Transform all splits using training parameters.

        Dataset trainProcessed =
            preprocessor.transform(split.train);

        Dataset validationProcessed =
            preprocessor.transform(split.validation);

        Dataset testProcessed =
            preprocessor.transform(split.test);

        // Create output directory.

        fs::create_directories("data/processed");

        saveCSV(
            trainProcessed,
            "data/processed/train.csv"
        );

        saveCSV(
            validationProcessed,
            "data/processed/validation.csv"
        );

        saveCSV(
            testProcessed,
            "data/processed/test.csv"
        );

        std::cout << "\nPreprocessing completed successfully.\n";

        std::cout << "Features: "
                  << preprocessor.getFeatureCount()
                  << '\n';

        std::cout << "Output files:\n";
        std::cout << "  data/processed/train.csv\n";
        std::cout << "  data/processed/validation.csv\n";
        std::cout << "  data/processed/test.csv\n";

        if (excludePreviousGrades) {
            std::cout << "\nG1 and G2 were excluded.\n";
        } else {
            std::cout << "\nG1 and G2 were included.\n";
        }

    } catch (const std::exception& error) {

        std::cerr << "\nError: "
                  << error.what()
                  << '\n';

        return 1;
    }

    return 0;
}
