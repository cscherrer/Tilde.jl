# Can Julia's own lowering serve as a scope-resolution oracle?
# Shadowed names should come out as distinct slots.
function shadowy(n)
    x = 1.0
    let x = 2
        y = x
    end
    for i in 1:n
        x = x + i          # assigns the outer x (soft scope inside function)
        local z = i
    end
    g = t -> (x = t; x)    # closure captures and reassigns outer x
    g(3.0)
    return x
end

function scope_oracle()
    ci = only(code_lowered(shadowy, (Int,)))
    (slotnames = ci.slotnames, result = shadowy(2))
end

scope_oracle()
