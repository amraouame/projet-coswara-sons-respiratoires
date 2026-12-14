## Supervisé (CV groupée sur le train, puis test)

| embedding   | config                           | classifier   | CV_AUC        |   test_AUC |   test_sensitivity |   test_specificity |
|:------------|:---------------------------------|:-------------|:--------------|-----------:|-------------------:|-------------------:|
| beats       | breathing-deep                   | SVM          | 0.741 ± 0.048 |      0.792 |              0.698 |              0.739 |
| beats       | breathing-deep                   | PCA+SVM      | 0.741 ± 0.048 |      0.79  |              0.628 |              0.775 |
| beats       | breathing-deep                   | LightGBM     | 0.718 ± 0.051 |      0.792 |              0.302 |              0.919 |
| beats       | breathing-deep                   | kNN          | 0.73 ± 0.045  |      0.768 |              0.558 |              0.775 |
| beats       | breathing-shallow                | SVM          | 0.69 ± 0.037  |      0.824 |              0.512 |              0.925 |
| beats       | breathing-shallow                | PCA+SVM      | 0.691 ± 0.035 |      0.822 |              0.659 |              0.813 |
| beats       | breathing-shallow                | LightGBM     | 0.668 ± 0.049 |      0.795 |              0.366 |              0.972 |
| beats       | breathing-shallow                | kNN          | 0.68 ± 0.049  |      0.813 |              0.756 |              0.701 |
| beats       | cough-heavy                      | SVM          | 0.762 ± 0.034 |      0.805 |              0.758 |              0.781 |
| beats       | cough-heavy                      | PCA+SVM      | 0.764 ± 0.034 |      0.799 |              0.742 |              0.763 |
| beats       | cough-heavy                      | LightGBM     | 0.739 ± 0.035 |      0.796 |              0.452 |              0.895 |
| beats       | cough-heavy                      | kNN          | 0.703 ± 0.037 |      0.76  |              0.661 |              0.754 |
| beats       | cough-shallow                    | SVM          | 0.735 ± 0.051 |      0.812 |              0.7   |              0.796 |
| beats       | cough-shallow                    | PCA+SVM      | 0.731 ± 0.053 |      0.815 |              0.733 |              0.752 |
| beats       | cough-shallow                    | LightGBM     | 0.729 ± 0.049 |      0.792 |              0.5   |              0.912 |
| beats       | cough-shallow                    | kNN          | 0.684 ± 0.056 |      0.784 |              0.533 |              0.841 |
| beats       | fusion (4 modalités concaténées) | SVM          | 0.736 ± 0.046 |      0.834 |              0.688 |              0.827 |
| beats       | fusion (4 modalités concaténées) | PCA+SVM      | 0.739 ± 0.044 |      0.833 |              0.656 |              0.827 |
| beats       | fusion (4 modalités concaténées) | LightGBM     | 0.716 ± 0.041 |      0.785 |              0.188 |              0.918 |
| beats       | fusion (4 modalités concaténées) | kNN          | 0.728 ± 0.054 |      0.787 |              0.781 |              0.643 |
| beats       | pooled (4 enreg./participant)    | SVM          | 0.743 ± 0.022 |    nan     |            nan     |            nan     |
| beats       | pooled (4 enreg./participant)    | PCA+SVM      | 0.739 ± 0.022 |    nan     |            nan     |            nan     |
| beats       | pooled (4 enreg./participant)    | LightGBM     | 0.733 ± 0.023 |    nan     |            nan     |            nan     |
| beats       | pooled (4 enreg./participant)    | kNN          | 0.708 ± 0.027 |    nan     |            nan     |            nan     |
| clap        | breathing-deep                   | SVM          | 0.702 ± 0.051 |      0.753 |              0.744 |              0.712 |
| clap        | breathing-deep                   | PCA+SVM      | 0.698 ± 0.051 |      0.753 |              0.837 |              0.595 |
| clap        | breathing-deep                   | LightGBM     | 0.698 ± 0.048 |      0.717 |              0.349 |              0.883 |
| clap        | breathing-deep                   | kNN          | 0.668 ± 0.041 |      0.707 |              0.512 |              0.802 |
| clap        | breathing-shallow                | SVM          | 0.625 ± 0.035 |      0.749 |              0.634 |              0.776 |
| clap        | breathing-shallow                | PCA+SVM      | 0.624 ± 0.037 |      0.742 |              0.561 |              0.794 |
| clap        | breathing-shallow                | LightGBM     | 0.637 ± 0.035 |      0.762 |              0.341 |              0.935 |
| clap        | breathing-shallow                | kNN          | 0.61 ± 0.038  |      0.733 |              0.561 |              0.804 |
| clap        | cough-heavy                      | SVM          | 0.746 ± 0.029 |      0.764 |              0.726 |              0.684 |
| clap        | cough-heavy                      | PCA+SVM      | 0.743 ± 0.029 |      0.762 |              0.629 |              0.781 |
| clap        | cough-heavy                      | LightGBM     | 0.732 ± 0.029 |      0.755 |              0.484 |              0.895 |
| clap        | cough-heavy                      | kNN          | 0.729 ± 0.039 |      0.718 |              0.79  |              0.588 |
| clap        | cough-shallow                    | SVM          | 0.713 ± 0.061 |      0.779 |              0.533 |              0.832 |
| clap        | cough-shallow                    | PCA+SVM      | 0.71 ± 0.063  |      0.776 |              0.533 |              0.841 |
| clap        | cough-shallow                    | LightGBM     | 0.717 ± 0.053 |      0.738 |              0.383 |              0.85  |
| clap        | cough-shallow                    | kNN          | 0.66 ± 0.045  |      0.693 |              0.567 |              0.726 |
| clap        | fusion (4 modalités concaténées) | SVM          | 0.735 ± 0.042 |      0.724 |              0.719 |              0.582 |
| clap        | fusion (4 modalités concaténées) | PCA+SVM      | 0.733 ± 0.043 |      0.728 |              0.75  |              0.551 |
| clap        | fusion (4 modalités concaténées) | LightGBM     | 0.741 ± 0.058 |      0.706 |              0.375 |              0.908 |
| clap        | fusion (4 modalités concaténées) | kNN          | 0.669 ± 0.051 |      0.77  |              0.5   |              0.765 |
| clap        | pooled (4 enreg./participant)    | SVM          | 0.708 ± 0.019 |    nan     |            nan     |            nan     |
| clap        | pooled (4 enreg./participant)    | PCA+SVM      | 0.702 ± 0.02  |    nan     |            nan     |            nan     |
| clap        | pooled (4 enreg./participant)    | LightGBM     | 0.695 ± 0.02  |    nan     |            nan     |            nan     |
| clap        | pooled (4 enreg./participant)    | kNN          | 0.675 ± 0.025 |    nan     |            nan     |            nan     |
| mfcc        | breathing-deep                   | SVM          | 0.675 ± 0.059 |      0.782 |              0.488 |              0.874 |
| mfcc        | breathing-deep                   | PCA+SVM      | 0.671 ± 0.058 |      0.761 |              0.698 |              0.712 |
| mfcc        | breathing-deep                   | LightGBM     | 0.688 ± 0.052 |      0.753 |              0.349 |              0.937 |
| mfcc        | breathing-deep                   | kNN          | 0.6 ± 0.051   |      0.774 |              0.651 |              0.829 |
| mfcc        | breathing-shallow                | SVM          | 0.613 ± 0.051 |      0.703 |              0.659 |              0.645 |
| mfcc        | breathing-shallow                | PCA+SVM      | 0.61 ± 0.051  |      0.709 |              0.561 |              0.72  |
| mfcc        | breathing-shallow                | LightGBM     | 0.606 ± 0.06  |      0.736 |              0.317 |              0.935 |
| mfcc        | breathing-shallow                | kNN          | 0.585 ± 0.048 |      0.664 |              0.537 |              0.71  |
| mfcc        | cough-heavy                      | SVM          | 0.683 ± 0.033 |      0.743 |              0.5   |              0.807 |
| mfcc        | cough-heavy                      | PCA+SVM      | 0.682 ± 0.032 |      0.725 |              0.532 |              0.789 |
| mfcc        | cough-heavy                      | LightGBM     | 0.68 ± 0.041  |      0.737 |              0.435 |              0.886 |
| mfcc        | cough-heavy                      | kNN          | 0.6 ± 0.056   |      0.652 |              0.452 |              0.772 |
| mfcc        | cough-shallow                    | SVM          | 0.676 ± 0.052 |      0.732 |              0.717 |              0.611 |
| mfcc        | cough-shallow                    | PCA+SVM      | 0.676 ± 0.051 |      0.732 |              0.433 |              0.823 |
| mfcc        | cough-shallow                    | LightGBM     | 0.682 ± 0.042 |      0.783 |              0.4   |              0.938 |
| mfcc        | cough-shallow                    | kNN          | 0.643 ± 0.049 |      0.688 |              0.55  |              0.69  |
| mfcc        | fusion (4 modalités concaténées) | SVM          | 0.629 ± 0.052 |      0.786 |              0.781 |              0.694 |
| mfcc        | fusion (4 modalités concaténées) | PCA+SVM      | 0.642 ± 0.048 |      0.782 |              0.688 |              0.847 |
| mfcc        | fusion (4 modalités concaténées) | LightGBM     | 0.653 ± 0.039 |      0.74  |              0.156 |              0.969 |
| mfcc        | fusion (4 modalités concaténées) | kNN          | 0.603 ± 0.066 |      0.751 |              0.594 |              0.765 |
| mfcc        | pooled (4 enreg./participant)    | SVM          | 0.672 ± 0.026 |    nan     |            nan     |            nan     |
| mfcc        | pooled (4 enreg./participant)    | PCA+SVM      | 0.669 ± 0.027 |    nan     |            nan     |            nan     |
| mfcc        | pooled (4 enreg./participant)    | LightGBM     | 0.688 ± 0.027 |    nan     |            nan     |            nan     |
| mfcc        | pooled (4 enreg./participant)    | kNN          | 0.613 ± 0.027 |    nan     |            nan     |            nan     |
| wav2vec2    | breathing-deep                   | SVM          | 0.723 ± 0.043 |      0.762 |              0.767 |              0.64  |
| wav2vec2    | breathing-deep                   | PCA+SVM      | 0.724 ± 0.044 |      0.767 |              0.651 |              0.766 |
| wav2vec2    | breathing-deep                   | LightGBM     | 0.714 ± 0.024 |      0.754 |              0.372 |              0.892 |
| wav2vec2    | breathing-deep                   | kNN          | 0.685 ± 0.031 |      0.718 |              0.535 |              0.748 |
| wav2vec2    | breathing-shallow                | SVM          | 0.627 ± 0.045 |      0.697 |              0.707 |              0.579 |
| wav2vec2    | breathing-shallow                | PCA+SVM      | 0.628 ± 0.046 |      0.696 |              0.732 |              0.505 |
| wav2vec2    | breathing-shallow                | LightGBM     | 0.637 ± 0.036 |      0.666 |              0.171 |              0.916 |
| wav2vec2    | breathing-shallow                | kNN          | 0.637 ± 0.035 |      0.683 |              0.61  |              0.664 |
| wav2vec2    | cough-heavy                      | SVM          | 0.662 ± 0.041 |      0.711 |              0.677 |              0.649 |
| wav2vec2    | cough-heavy                      | PCA+SVM      | 0.664 ± 0.04  |      0.712 |              0.677 |              0.64  |
| wav2vec2    | cough-heavy                      | LightGBM     | 0.652 ± 0.035 |      0.682 |              0.194 |              0.93  |
| wav2vec2    | cough-heavy                      | kNN          | 0.608 ± 0.045 |      0.677 |              0.726 |              0.465 |
| wav2vec2    | cough-shallow                    | SVM          | 0.662 ± 0.053 |      0.795 |              0.583 |              0.77  |
| wav2vec2    | cough-shallow                    | PCA+SVM      | 0.66 ± 0.05   |      0.799 |              0.567 |              0.796 |
| wav2vec2    | cough-shallow                    | LightGBM     | 0.626 ± 0.051 |      0.722 |              0.133 |              0.929 |
| wav2vec2    | cough-shallow                    | kNN          | 0.62 ± 0.05   |      0.661 |              0.383 |              0.832 |
| wav2vec2    | fusion (4 modalités concaténées) | SVM          | 0.681 ± 0.054 |      0.741 |              0.562 |              0.776 |
| wav2vec2    | fusion (4 modalités concaténées) | PCA+SVM      | 0.683 ± 0.053 |      0.743 |              0.562 |              0.786 |
| wav2vec2    | fusion (4 modalités concaténées) | LightGBM     | 0.684 ± 0.054 |      0.671 |              0.219 |              0.969 |
| wav2vec2    | fusion (4 modalités concaténées) | kNN          | 0.63 ± 0.068  |      0.648 |              0.469 |              0.673 |
| wav2vec2    | pooled (4 enreg./participant)    | SVM          | 0.674 ± 0.027 |    nan     |            nan     |            nan     |
| wav2vec2    | pooled (4 enreg./participant)    | PCA+SVM      | 0.673 ± 0.027 |    nan     |            nan     |            nan     |
| wav2vec2    | pooled (4 enreg./participant)    | LightGBM     | 0.664 ± 0.025 |    nan     |            nan     |            nan     |
| wav2vec2    | pooled (4 enreg./participant)    | kNN          | 0.643 ± 0.023 |    nan     |            nan     |            nan     |

## Meilleure configuration par encodeur (choisie sur la CV, pas sur le test)

| embedding   | config         | classifier   |   cv_AUC |   test_AUC |   test_sensitivity |   test_specificity |
|:------------|:---------------|:-------------|---------:|-----------:|-------------------:|-------------------:|
| beats       | cough-heavy    | PCA+SVM      |    0.764 |      0.799 |              0.742 |              0.763 |
| clap        | cough-heavy    | SVM          |    0.746 |      0.764 |              0.726 |              0.684 |
| wav2vec2    | breathing-deep | PCA+SVM      |    0.724 |      0.767 |              0.651 |              0.766 |
| mfcc        | breathing-deep | LightGBM     |    0.688 |      0.753 |              0.349 |              0.937 |

## Effet de fuite : 4 enregistrements par participant

|                          |   CV non groupée |   CV groupée |   écart (fuite) |
|:-------------------------|-----------------:|-------------:|----------------:|
| ('beats', 'LightGBM')    |            0.777 |        0.733 |           0.045 |
| ('beats', 'PCA+SVM')     |            0.791 |        0.739 |           0.052 |
| ('beats', 'SVM')         |            0.795 |        0.743 |           0.052 |
| ('beats', 'kNN')         |            0.762 |        0.708 |           0.054 |
| ('clap', 'LightGBM')     |            0.717 |        0.695 |           0.022 |
| ('clap', 'PCA+SVM')      |            0.72  |        0.702 |           0.018 |
| ('clap', 'SVM')          |            0.728 |        0.708 |           0.02  |
| ('clap', 'kNN')          |            0.7   |        0.675 |           0.025 |
| ('mfcc', 'LightGBM')     |            0.718 |        0.688 |           0.03  |
| ('mfcc', 'PCA+SVM')      |            0.708 |        0.669 |           0.039 |
| ('mfcc', 'SVM')          |            0.713 |        0.672 |           0.041 |
| ('mfcc', 'kNN')          |            0.674 |        0.613 |           0.06  |
| ('wav2vec2', 'LightGBM') |            0.69  |        0.664 |           0.026 |
| ('wav2vec2', 'PCA+SVM')  |            0.707 |        0.673 |           0.034 |
| ('wav2vec2', 'SVM')      |            0.71  |        0.674 |           0.035 |
| ('wav2vec2', 'kNN')      |            0.683 |        0.643 |           0.039 |

## Non supervisé (train)

| model    | modality          | method       |   k |   noise_frac |   silhouette |   ARI_covid |   NMI_covid |   NMI_status3 |   NMI_any_symptom |   NMI_g |   NMI_period |
|:---------|:------------------|:-------------|----:|-------------:|-------------:|------------:|------------:|--------------:|------------------:|--------:|-------------:|
| beats    | breathing-deep    | kmeans       |   2 |        0     |        0.092 |       0.077 |       0.039 |         0.036 |             0.034 |   0.003 |        0.017 |
| beats    | breathing-deep    | gmm          |   2 |        0     |        0.059 |       0.039 |       0.017 |         0.013 |             0.006 |   0.011 |        0.004 |
| beats    | breathing-deep    | umap+hdbscan |  14 |        0.329 |        0.508 |       0.001 |       0.061 |         0.063 |             0.025 |   0.017 |        0.02  |
| beats    | breathing-shallow | kmeans       |   2 |        0     |        0.091 |       0.031 |       0.014 |         0.011 |             0.007 |   0.006 |        0.018 |
| beats    | breathing-shallow | gmm          |   2 |        0     |        0.08  |       0.034 |       0.011 |         0.008 |             0.004 |   0.015 |        0.004 |
| beats    | breathing-shallow | umap+hdbscan |  13 |        0.387 |        0.508 |       0.036 |       0.046 |         0.05  |             0.025 |   0.009 |        0.014 |
| beats    | cough-heavy       | kmeans       |   2 |        0     |        0.106 |       0.008 |       0.004 |         0.004 |             0.008 |   0     |        0.001 |
| beats    | cough-heavy       | gmm          |   2 |        0     |        0.079 |       0.009 |       0.004 |         0.004 |             0.003 |   0.002 |        0.003 |
| beats    | cough-heavy       | umap+hdbscan |  10 |        0.436 |        0.428 |       0.001 |       0.024 |         0.03  |             0.033 |   0.014 |        0.026 |
| beats    | cough-shallow     | kmeans       |   2 |        0     |        0.077 |       0.002 |       0.003 |         0.007 |             0.011 |   0     |        0.001 |
| beats    | cough-shallow     | gmm          |   2 |        0     |        0.065 |       0.005 |       0.001 |         0.001 |             0     |   0.005 |        0     |
| beats    | cough-shallow     | umap+hdbscan |   9 |        0.365 |        0.412 |       0.012 |       0.025 |         0.028 |             0.023 |   0.023 |        0.026 |
| clap     | breathing-deep    | kmeans       |   2 |        0     |        0.12  |       0.117 |       0.069 |         0.055 |             0.024 |   0.014 |        0.013 |
| clap     | breathing-deep    | gmm          |   2 |        0     |        0.092 |       0.044 |       0.023 |         0.019 |             0.009 |   0.009 |        0.008 |
| clap     | breathing-deep    | umap+hdbscan |   6 |        0.174 |        0.316 |       0.032 |       0.025 |         0.023 |             0.012 |   0.009 |        0.013 |
| clap     | breathing-shallow | kmeans       |   2 |        0     |        0.115 |       0.05  |       0.025 |         0.02  |             0.01  |   0.019 |        0.008 |
| clap     | breathing-shallow | gmm          |   2 |        0     |        0.107 |       0.05  |       0.014 |         0.011 |             0.007 |   0.023 |        0.005 |
| clap     | breathing-shallow | umap+hdbscan |   9 |        0.474 |        0.4   |       0.008 |       0.011 |         0.012 |             0.007 |   0.012 |        0.014 |
| clap     | cough-heavy       | kmeans       |   2 |        0     |        0.228 |       0.035 |       0.012 |         0.012 |             0.015 |   0.001 |        0.006 |
| clap     | cough-heavy       | gmm          |   3 |        0     |        0.065 |       0.038 |       0.028 |         0.025 |             0.018 |   0.008 |        0.011 |
| clap     | cough-heavy       | umap+hdbscan |   7 |        0.338 |        0.257 |       0.014 |       0.015 |         0.016 |             0.015 |   0.025 |        0.011 |
| clap     | cough-shallow     | kmeans       |   2 |        0     |        0.182 |       0     |       0.006 |         0.005 |             0.005 |   0     |        0.001 |
| clap     | cough-shallow     | gmm          |   3 |        0     |        0.031 |       0.025 |       0.008 |         0.006 |             0.003 |   0.008 |        0.003 |
| clap     | cough-shallow     | umap+hdbscan |  11 |        0.276 |        0.272 |       0.007 |       0.016 |         0.018 |             0.012 |   0.012 |        0.012 |
| mfcc     | breathing-deep    | kmeans       |   2 |        0     |        0.268 |       0.032 |       0.008 |         0.008 |             0.007 |   0     |        0.001 |
| mfcc     | breathing-deep    | gmm          |   5 |        0     |       -0.038 |       0.042 |       0.03  |         0.029 |             0.018 |   0.01  |        0.001 |
| mfcc     | breathing-deep    | umap+hdbscan |   7 |        0.195 |        0.42  |      -0.017 |       0.012 |         0.021 |             0.012 |   0.003 |        0.007 |
| mfcc     | breathing-shallow | kmeans       |   2 |        0     |        0.234 |       0.013 |       0.003 |         0.003 |             0.001 |   0.001 |        0.002 |
| mfcc     | breathing-shallow | gmm          |   4 |        0     |       -0.021 |       0.018 |       0.011 |         0.009 |             0.007 |   0.011 |        0.004 |
| mfcc     | breathing-shallow | umap+hdbscan |   6 |        0.213 |        0.417 |      -0.024 |       0.028 |         0.031 |             0.011 |   0.004 |        0.003 |
| mfcc     | cough-heavy       | kmeans       |   2 |        0     |        0.119 |       0.01  |       0.005 |         0.008 |             0.012 |   0.012 |        0.015 |
| mfcc     | cough-heavy       | gmm          |   3 |        0     |       -0.019 |       0.005 |       0.005 |         0.008 |             0.005 |   0.011 |        0.002 |
| mfcc     | cough-heavy       | umap+hdbscan |   8 |        0.504 |        0.438 |      -0.008 |       0.008 |         0.012 |             0.006 |   0.019 |        0.009 |
| mfcc     | cough-shallow     | kmeans       |   2 |        0     |        0.131 |       0.018 |       0.006 |         0.006 |             0.01  |   0.001 |        0.011 |
| mfcc     | cough-shallow     | gmm          |   3 |        0     |       -0.023 |       0.019 |       0.01  |         0.011 |             0.003 |   0.012 |        0     |
| mfcc     | cough-shallow     | umap+hdbscan |  10 |        0.395 |        0.372 |       0.023 |       0.032 |         0.035 |             0.02  |   0.013 |        0.02  |
| wav2vec2 | breathing-deep    | kmeans       |   2 |        0     |        0.1   |      -0.006 |       0.033 |         0.026 |             0.008 |   0.006 |        0.002 |
| wav2vec2 | breathing-deep    | gmm          |   2 |        0     |        0.056 |       0.002 |       0     |         0.002 |             0.004 |   0.006 |        0.002 |
| wav2vec2 | breathing-deep    | umap+hdbscan |   9 |        0.398 |        0.395 |      -0     |       0.034 |         0.031 |             0.01  |   0.009 |        0.009 |
| wav2vec2 | breathing-shallow | kmeans       |   2 |        0     |        0.142 |      -0.014 |       0.001 |         0.003 |             0.001 |   0.006 |        0.001 |
| wav2vec2 | breathing-shallow | gmm          |   2 |        0     |        0.068 |       0.008 |       0.001 |         0.004 |             0     |   0.002 |        0.005 |
| wav2vec2 | breathing-shallow | umap+hdbscan |   7 |        0.355 |        0.391 |       0.015 |       0.015 |         0.018 |             0.009 |   0.006 |        0.01  |
| wav2vec2 | cough-heavy       | kmeans       |   2 |        0     |        0.045 |      -0.005 |       0.001 |         0.001 |             0.001 |   0.002 |        0     |
| wav2vec2 | cough-heavy       | gmm          |   2 |        0     |        0.034 |       0.002 |       0.001 |         0.002 |             0.002 |   0     |        0     |
| wav2vec2 | cough-heavy       | umap+hdbscan |   2 |        0.001 |        0.514 |       0.006 |       0.004 |         0.003 |             0.003 |   0.029 |        0.004 |
| wav2vec2 | cough-shallow     | kmeans       |   2 |        0     |        0.047 |      -0.003 |       0     |         0     |             0.001 |   0.005 |        0.005 |
| wav2vec2 | cough-shallow     | gmm          |   2 |        0     |        0.011 |      -0.001 |       0     |         0     |             0.002 |   0     |        0     |
| wav2vec2 | cough-shallow     | umap+hdbscan |   2 |        0.003 |        0.521 |       0.002 |       0.003 |         0.008 |             0.005 |   0.025 |        0.004 |