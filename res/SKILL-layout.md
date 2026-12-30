# Rendered-layout skill (CSS, HTML templates)
A wrong CSS rule fails as silently as a right one: it parses, and no test catches it. Measure the rendered page; "should look better now" is not a check.

## Measure with `screenshot`
`screenshot(path="out/page/index.html", selector=".video, .caption")` shows the BUILT page, not the template, and gives x, y and size of every match in px and its distance to the match before. Write no script for that.
- Turn the complaint into ONE number before the first edit, or you cannot tell a fix from a coincidence.
- Change ONE rule, take the same number again, report both (`240 -> 8`).
- Number unchanged: the diagnosis was wrong. Revert that edit before trying another.
- Then look at the rest: every match, a narrow and a wide `width`, other pages using the same class.

## Space you did not write
It is one of: margin, padding, gap, line-height, or leftover track space. Name which before touching a property.
- Leftover track space: another item sizes the row, usually a tall one in the next column that spans it. Measure that item too.
- Give the tall spanning item its own `1fr` row, placed LAST, or put the two parts that belong together in one wrapper.
- Every child of a grid or flex container is its own item, each inline element and text run too: a caption with `<b>` in it is 3 items.

## Nothing to render with
No browser and no way to install one: say so in your FIRST reply and ask how the user wants it verified.
