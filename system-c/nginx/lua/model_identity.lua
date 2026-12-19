local M={}

local expected={
    CU={variant='CU',model_id='CU__xgboost__T00__100000',
        artifact_sha256='d15a490add0d39d3489a9f61861e8adec9c8812e12e8597636314b06d5b250b8',
        feature_count=15},
    CW={variant='CW',model_id='CW__xgboost__T00__400000',
        artifact_sha256='99531b48308e63bf0082771235365cb740696bec4c8ee00c97ba2c308719b89d',
        feature_count=12},
}

function M.validate(response,variant)
    variant=variant or 'CU'
    local identity=expected[variant]
    if not identity then return false,'unsupported_model_variant' end
    if type(response)~='table' then return false,'invalid_prediction_response_type' end
    if response.model_variant~=identity.variant then return false,'model_identity_variant_mismatch' end
    if response.model_id~=identity.model_id then return false,'model_identity_id_mismatch' end
    if response.artifact_sha256~=identity.artifact_sha256 then
        return false,'model_identity_checksum_mismatch'
    end
    if response.feature_count~=identity.feature_count then
        return false,'model_identity_feature_count_mismatch'
    end
    return true
end

return M
