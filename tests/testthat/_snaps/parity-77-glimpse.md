# glimpse() snapshots

    Code
      dplyr::glimpse(eager)
    Output
      Rows: 12
      Columns: 9
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 10.00, 0.50, 7.00, 8.00, 9.00, ~
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, NA
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb", "longlonglonglonglonglonglo~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE,~
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-03, 2024-01-04, 2024-01-05, 2024~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 11:00:00, 2024-01-01 12:00:00, ~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1
    Code
      dplyr::glimpse(eager, width = 40)
    Output
      Rows: 12
      Columns: 9
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA~
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, ~
      $ s     <chr> "a", NA, "NA", "say \"hi~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, T~
      $ dt    <date> 2024-01-01, 2024-01-02,~
      $ ts    <dttm> 2024-01-01 10:00:00, 20~
      $ f     <fct> x, NA, y, x, x, x, x, x,~
      $ o     <ord> lo, hi, lo, hi, lo, hi, ~
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, ~
    Code
      dplyr::glimpse(dplyr::group_by(tbl_gpu(f3, lazy = FALSE), f, .drop = FALSE))
    Output
      Rows: 3
      Columns: 2
      Groups: f [3]
      $ f <fct> a, a, b
      $ x <int> 1, 2, 3
    Code
      dplyr::glimpse(dplyr::rowwise(eager, s))
    Output
      Rows: 12
      Columns: 9
      Rowwise: s
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 10.00, 0.50, 7.00, 8.00, 9.00, ~
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, NA
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb", "longlonglonglonglonglonglo~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE,~
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-03, 2024-01-04, 2024-01-05, 2024~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 11:00:00, 2024-01-01 12:00:00, ~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1
    Code
      dplyr::glimpse(tbl_gpu(df[0, ], lazy = FALSE))
    Output
      Rows: 0
      Columns: 9
      $ d     <dbl> 
      $ i     <int> 
      $ s     <chr> 
      $ l     <lgl> 
      $ dt    <date> 
      $ ts    <dttm> 
      $ f     <fct> 
      $ o     <ord> 
      $ `a b` <int> 
    Code
      dplyr::glimpse(tbl_gpu(df[, 0], lazy = FALSE))
    Output
      Rows: 12
      Columns: 0
    Code
      dplyr::glimpse(dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d *
      2), f), width = 50)
    Output
      Rows: 12
      Columns: 10
      Lazy: 1 pending step ran for this preview; nothing is kept
      Groups: f [3]
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 1~
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,~
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE,~
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-0~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 1~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo~
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2~
      $ z     <dbl> 3.0, 4.0, NA, 6.0, NA, -8.5, 20.0,~

# glimpse() snapshot with ANSI colours

    Code
      dplyr::glimpse(eager, width = 60)
    Output
      Rows: 12
      Columns: 9
      $ d     [3m[90m<dbl>[39m[23m 1.50[90m, [39m2.00[90m, [39m[31mNA[39m[90m, [39m3.00[90m, [39m[31mNA[39m[90m, [39m-4.25[90m, [39m10.00[90m, [39m0.50~
      $ i     [3m[90m<int>[39m[23m 1[90m, [39m2[90m, [39m3[90m, [39m4[90m, [39m5[90m, [39m6[90m, [39m7[90m, [39m8[90m, [39m9[90m, [39m10[90m, [39m11[90m, [39m[31mNA[39m
      $ s     [3m[90m<chr>[39m[23m "a"[90m, [39m[31mNA[39m[90m, [39m"NA"[90m, [39m"say \"hi\""[90m, [39m"a\tb"[90m, [39m"longlo~
      $ l     [3m[90m<lgl>[39m[23m TRUE[90m, [39m[31mNA[39m[90m, [39mFALSE[90m, [39mTRUE[90m, [39mTRUE[90m, [39mTRUE[90m, [39mTRUE[90m, [39mTRU~
      $ dt    [3m[90m<date>[39m[23m 2024-01-01[90m, [39m2024-01-02[90m, [39m2024-01-03[90m, [39m2024-01-~
      $ ts    [3m[90m<dttm>[39m[23m 2024-01-01 10:00:00[90m, [39m2024-01-01 11:00:00[90m, [39m2~
      $ f     [3m[90m<fct>[39m[23m x[90m, [39m[31mNA[39m[90m, [39my[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx
      $ o     [3m[90m<ord>[39m[23m lo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m,[39m~
      $ `a b` [3m[90m<int>[39m[23m 12[90m, [39m11[90m, [39m10[90m, [39m9[90m, [39m8[90m, [39m7[90m, [39m6[90m, [39m5[90m, [39m4[90m, [39m3[90m, [39m2[90m, [39m1

