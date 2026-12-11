-- Highlighting tests for the Neovim plugin.
-- Run: nvim --clean --headless -l editor-support/tests/test-neovim.lua

local GROUPS = {
    comment = "Comment",
    string = "String",
    template = "PreProc",
    number = "Number",
    keyword = "Keyword",
    annotation = "StorageClass",
    type = "Type",
    constant = "Constant",
    ["function"] = "Function",
    builtin = "Special",
    field = "Identifier",
    operator = "Operator",
}

local tests_dir = vim.fs.dirname(vim.fs.abspath(debug.getinfo(1, "S").source:sub(2)))
local support_dir = vim.fs.dirname(tests_dir)
local fixture = tests_dir .. "/highlight.esl"
local example = vim.fs.dirname(support_dir) .. "/examples/example1.esl"

vim.opt.runtimepath:prepend(support_dir .. "/neovim")
vim.cmd("runtime! ftdetect/esl.lua")
vim.cmd("syntax on")

local function open(path)
    vim.v.errmsg = ""
    vim.cmd.edit(vim.fn.fnameescape(path))
    assert(vim.bo.filetype == "esl", path .. ": filetype is not esl")
    assert(vim.b.current_syntax == "esl", path .. ": syntax did not load")
    assert(vim.v.errmsg == "", path .. ": " .. vim.v.errmsg)
end

-- Return the group that the syntax group at a 1-based position links to.
local function group_at(row, col)
    local name = vim.fn.synIDattr(vim.fn.synID(row, col, 1), "name")
    if name == "" then
        return "none"
    end
    return vim.api.nvim_get_hl(0, { name = name, create = false }).link or "none"
end

open(fixture)
local failures, count, code_row = 0, 0, nil
for row, line in ipairs(vim.api.nvim_buf_get_lines(0, 0, -1, true)) do
    local spaces, class = line:match("^#(%s+)%^ (%l+)$")
    local col = spaces and #spaces + 2
    if not class then
        class = line:match("^# <%- (%l+)$")
        col = 1
    end
    if class then
        local want = class == "none" and "none" or assert(GROUPS[class], "Unknown class " .. class)
        local got = group_at(code_row, col)
        count = count + 1
        if got ~= want then
            failures = failures + 1
            print(("%s:%d: column %d of line %d: expected %s, got %s\n"):format(fixture, row, col - 1, code_row, want, got))
        end
    else
        code_row = row
    end
end

open(example)
for row, line in ipairs(vim.api.nvim_buf_get_lines(0, 0, -1, true)) do
    for col = 1, #line do
        group_at(row, col)
    end
end

print(("%d assertions, %d failures\n"):format(count, failures))
os.exit(count > 0 and failures == 0 and 0 or 1)
