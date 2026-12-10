# print() and format() snapshots

    Code
      print(eager)
    Output
      # A tbl_gpu: 12 x 9
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 10.00, 0.50, 7.00, 8.00
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb", "longlonglonglonglonglonglo~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-03, 2024-01-04, 2024-01-05, 2024~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 11:00:00, 2024-01-01 12:00:00, 2~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo, hi
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3
    Code
      print(eager, width = 40)
    Output
      # A tbl_gpu: 12 x 9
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
      print(dplyr::group_by(eager, f, .drop = FALSE))
    Output
      # A tbl_gpu: 12 x 9
      # Groups:    f [4]
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 10.00, 0.50, 7.00, 8.00
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb", "longlonglonglonglonglonglo~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-03, 2024-01-04, 2024-01-05, 2024~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 11:00:00, 2024-01-01 12:00:00, 2~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo, hi
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3
    Code
      print(dplyr::rowwise(eager, s))
    Output
      # A tbl_gpu: 12 x 9
      # Rowwise:   s
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA, -4.25, 10.00, 0.50, 7.00, 8.00
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
      $ s     <chr> "a", NA, "NA", "say \"hi\"", "a\tb", "longlonglonglonglonglonglo~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE
      $ dt    <date> 2024-01-01, 2024-01-02, 2024-01-03, 2024-01-04, 2024-01-05, 2024~
      $ ts    <dttm> 2024-01-01 10:00:00, 2024-01-01 11:00:00, 2024-01-01 12:00:00, 2~
      $ f     <fct> x, NA, y, x, x, x, x, x, x, x
      $ o     <ord> lo, hi, lo, hi, lo, hi, lo, hi, lo, hi
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, 5, 4, 3
    Code
      print(tbl_gpu(df[0, ], lazy = FALSE))
    Output
      # A tbl_gpu: 0 x 9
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
      print(tbl_gpu(df[, 0], lazy = FALSE))
    Output
      # A tbl_gpu: 12 x 0
    Code
      print(lz, width = 30)
    Output
      # A tbl_gpu [lazy]: 12 x 10
      $ d     <dbl> 1.50, 2.00, NA~
      $ i     <int> 1, 2, 3, 4, 5,~
      $ s     <chr> "a", NA, "NA",~
      $ l     <lgl> TRUE, NA, FALS~
      $ dt    <date> 2024-01-01, 2~
      $ ts    <dttm> 2024-01-01 10~
      $ f     <fct> x, NA, y, x, x~
      $ o     <ord> lo, hi, lo, hi~
      $ `a b` <int> 12, 11, 10, 9,~
      $ z     <dbl> 3.0, 4.0, NA, ~
      # i Use collect() to get the
      #   data and explain() to see
      #   the plan
    Code
      print(dplyr::group_by(lz, f), width = 40)
    Output
      # A tbl_gpu [lazy]: 12 x 10
      # Groups:    f [3]
      $ d     <dbl> 1.50, 2.00, NA, 3.00, NA~
      $ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, ~
      $ s     <chr> "a", NA, "NA", "say \"hi~
      $ l     <lgl> TRUE, NA, FALSE, TRUE, T~
      $ dt    <date> 2024-01-01, 2024-01-02,~
      $ ts    <dttm> 2024-01-01 10:00:00, 20~
      $ f     <fct> x, NA, y, x, x, x, x, x,~
      $ o     <ord> lo, hi, lo, hi, lo, hi, ~
      $ `a b` <int> 12, 11, 10, 9, 8, 7, 6, ~
      $ z     <dbl> 3.0, 4.0, NA, 6.0, NA, -~
      # i Use collect() to get the data and
      #   explain() to see the plan
    Code
      print(dplyr::group_by(p77_unmaterialized(df), s), width = 40)
    Output
      # A tbl_gpu [lazy, not materialized]
      # Schema: d <dbl>, i <int>, s <chr>,
      #   l <lgl>, dt <date>, ts <dttm>,
      #   f <fct>, o <ord>, a b <int>
      # Operations pending: 0
      # Groups:    s
      # i Use collect() to get the data and
      #   explain() to see the plan
    Code
      format(eager, width = 40)
    Output
       [1] "# A tbl_gpu: 12 x 9"                           
       [2] "$ d     <dbl> 1.50, 2.00, NA, 3.00, NA~"       
       [3] "$ i     <int> 1, 2, 3, 4, 5, 6, 7, 8, ~"       
       [4] "$ s     <chr> \"a\", NA, \"NA\", \"say \\\"hi~"
       [5] "$ l     <lgl> TRUE, NA, FALSE, TRUE, T~"       
       [6] "$ dt    <date> 2024-01-01, 2024-01-02,~"       
       [7] "$ ts    <dttm> 2024-01-01 10:00:00, 20~"       
       [8] "$ f     <fct> x, NA, y, x, x, x, x, x,~"       
       [9] "$ o     <ord> lo, hi, lo, hi, lo, hi, ~"       
      [10] "$ `a b` <int> 12, 11, 10, 9, 8, 7, 6, ~"       

# print() snapshots with ANSI colours

    Code
      print(tbl_gpu(df, lazy = FALSE), width = 50)
    Output
      [90m# A tbl_gpu: 12 x 9[39m
      $ d     [3m[90m<dbl>[39m[23m 1.50[90m, [39m2.00[90m, [39m[31mNA[39m[90m, [39m3.00[90m, [39m[31mNA[39m[90m, [39m-4.25[90m, [39m1~
      $ i     [3m[90m<int>[39m[23m 1[90m, [39m2[90m, [39m3[90m, [39m4[90m, [39m5[90m, [39m6[90m, [39m7[90m, [39m8[90m, [39m9[90m, [39m10
      $ s     [3m[90m<chr>[39m[23m "a"[90m, [39m[31mNA[39m[90m, [39m"NA"[90m, [39m"say \"hi\""[90m, [39m"a\tb~
      $ l     [3m[90m<lgl>[39m[23m TRUE[90m, [39m[31mNA[39m[90m, [39mFALSE[90m, [39mTRUE[90m, [39mTRUE[90m, [39mTRUE[90m,[39m~
      $ dt    [3m[90m<date>[39m[23m 2024-01-01[90m, [39m2024-01-02[90m, [39m2024-01-03~
      $ ts    [3m[90m<dttm>[39m[23m 2024-01-01 10:00:00[90m, [39m2024-01-01 1~
      $ f     [3m[90m<fct>[39m[23m x[90m, [39m[31mNA[39m[90m, [39my[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx
      $ o     [3m[90m<ord>[39m[23m lo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39ml~
      $ `a b` [3m[90m<int>[39m[23m 12[90m, [39m11[90m, [39m10[90m, [39m9[90m, [39m8[90m, [39m7[90m, [39m6[90m, [39m5[90m, [39m4[90m, [39m3
    Code
      print(dplyr::group_by(lz, f), width = 40)
    Output
      [90m# A tbl_gpu [lazy]: 12 x 10[39m
      [90m# Groups:    f [3][39m
      $ d     [3m[90m<dbl>[39m[23m 1.50[90m, [39m2.00[90m, [39m[31mNA[39m[90m, [39m3.00[90m, [39m[31mNA[39m~
      $ i     [3m[90m<int>[39m[23m 1[90m, [39m2[90m, [39m3[90m, [39m4[90m, [39m5[90m, [39m6[90m, [39m7[90m, [39m8[90m, [39m~
      $ s     [3m[90m<chr>[39m[23m "a"[90m, [39m[31mNA[39m[90m, [39m"NA"[90m, [39m"say \"hi~
      $ l     [3m[90m<lgl>[39m[23m TRUE[90m, [39m[31mNA[39m[90m, [39mFALSE[90m, [39mTRUE[90m, [39mT~
      $ dt    [3m[90m<date>[39m[23m 2024-01-01[90m, [39m2024-01-02[90m,[39m~
      $ ts    [3m[90m<dttm>[39m[23m 2024-01-01 10:00:00[90m, [39m20~
      $ f     [3m[90m<fct>[39m[23m x[90m, [39m[31mNA[39m[90m, [39my[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m, [39mx[90m,[39m~
      $ o     [3m[90m<ord>[39m[23m lo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39mlo[90m, [39mhi[90m, [39m~
      $ `a b` [3m[90m<int>[39m[23m 12[90m, [39m11[90m, [39m10[90m, [39m9[90m, [39m8[90m, [39m7[90m, [39m6[90m, [39m~
      $ z     [3m[90m<dbl>[39m[23m 3.0[90m, [39m4.0[90m, [39m[31mNA[39m[90m, [39m6.0[90m, [39m[31mNA[39m[90m, [39m-~
      [90m# i Use collect() to get the data and[39m
      [90m#   explain() to see the plan[39m
    Code
      print(dplyr::group_by(p77_unmaterialized(df), s), width = 40)
    Output
      [90m# A tbl_gpu [lazy, not materialized][39m
      [90m# Schema: d <dbl>, i <int>, s <chr>,[39m
      [90m#   l <lgl>, dt <date>, ts <dttm>,[39m
      [90m#   f <fct>, o <ord>, a b <int>[39m
      [90m# Operations pending: 0[39m
      [90m# Groups:    s[39m
      [90m# i Use collect() to get the data and[39m
      [90m#   explain() to see the plan[39m

