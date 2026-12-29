export iid

iid(n::Integer...) = dist -> iid(dist, n...)

iid(dist, n...) = AbstractMeasure(dist)^n
