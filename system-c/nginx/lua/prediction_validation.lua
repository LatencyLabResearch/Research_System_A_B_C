local M={}

function M.nonnegative_finite(value)
    return type(value)=='number' and value==value and value>=0 and value<math.huge
end

return M
