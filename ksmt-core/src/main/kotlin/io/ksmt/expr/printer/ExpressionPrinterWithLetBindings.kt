package io.ksmt.expr.printer

import io.ksmt.expr.KApp
import io.ksmt.expr.KExpr

/**
 * Print expressions non-recursively.
 * Use let-bindings for common subexpressions to minimize result string.
 * */
class ExpressionPrinterWithLetBindings(private val minBindingLength: Int = DEFAULT_MIN_BINDING_LENGTH) {
    fun print(expr: KExpr<*>, out: StringBuilder) {
        val printOverride = expr.ctx.expressionPrintOverride
        val printers = hashMapOf<Any, SingleExpressionPrinter>()
        val hasMultipleOccurrences = hashSetOf<Any>()

        val nodeStack = arrayListOf<Any>(expr)
        while (nodeStack.isNotEmpty()) {
            val node = nodeStack.removeLast()

            if (node in printers) {
                hasMultipleOccurrences.add(node)
                continue
            }

            val printer = SingleExpressionPrinter(node)
            when (node) {
                is KExpr<*> -> if (printOverride?.tryPrint(node, printer) != true) node.print(printer)
                is PrintableObject -> node.print(printer)
            }
            printers[node] = printer
            nodeStack.addAll(printer.dependency)
        }

        val resolvedExpressionPrinters = hashMapOf<Any, SingleExpressionPrinter>()
        val letBindings = arrayListOf<Pair<String, SingleExpressionPrinter>>()
        val textBindings = hashMapOf<String, SingleExpressionPrinter>()

        fun bind(printer: SingleExpressionPrinter): SingleExpressionPrinter {
            val bindingName = "e!${letBindings.size + 1}"
            letBindings += bindingName to printer
            return SingleExpressionPrinter(printer.node).apply {
                append(bindingName)
                resolveDependencies(resolvedExpressionPrinters, minBindingLength)
            }
        }

        for (printer in orderDependenciesFirst(expr, printers)) {
            val node = printer.node
            val isConstant = node is KApp<*, *> && node.args.isEmpty()
            if (!isConstant) {
                for (text in printer.textPartsNotShorterThan(minBindingLength)) {
                    textBindings.getOrPut(text) {
                        bind(SingleExpressionPrinter(node).apply {
                            append(text)
                            resolveDependencies(resolvedExpressionPrinters, minBindingLength)
                        })
                    }
                }
                printer.replaceTextParts(textBindings)
            }
            printer.resolveDependencies(resolvedExpressionPrinters, minBindingLength)
            val isLongSharedExpression =
                node in hasMultipleOccurrences && !isConstant && printer.length >= minBindingLength
            if (node is PrintableObject || isLongSharedExpression) {
                resolvedExpressionPrinters[node] = bind(printer)
            } else {
                resolvedExpressionPrinters[node] = printer
            }
        }

        val exprPrinter = resolvedExpressionPrinters.getValue(expr)
        printToBuffer(out, letBindings, exprPrinter)
    }

    private fun orderDependenciesFirst(
        root: KExpr<*>,
        printers: Map<Any, SingleExpressionPrinter>
    ): List<SingleExpressionPrinter> {
        val ordered = arrayListOf<SingleExpressionPrinter>()
        val visited = hashSetOf<Any>()
        val stack = arrayListOf<Pair<Any, Boolean>>(root to false)
        while (stack.isNotEmpty()) {
            val (node, dependenciesDone) = stack.removeLast()
            val printer = printers.getValue(node)
            if (dependenciesDone) {
                ordered += printer
                continue
            }
            if (!visited.add(node)) continue
            stack += node to true
            printer.dependency.asReversed().forEach { if (it !in visited) stack += it to false }
        }
        return ordered
    }

    private fun printToBuffer(
        out: StringBuilder,
        letBindings: List<Pair<String, SingleExpressionPrinter>>,
        exprPrinter: SingleExpressionPrinter
    ) {
        if (letBindings.isNotEmpty()) {
            out.appendLine("(let (")
            for ((name, bindingPrinter) in letBindings) {
                out.append('(')
                out.append(name)
                out.append(' ')
                bindingPrinter.printToBuffer(out)
                out.appendLine(')')
            }
            out.appendLine(')')
        }

        exprPrinter.printToBuffer(out)

        if (letBindings.isNotEmpty()) {
            out.append(')')
        }
    }

    private class SingleExpressionPrinter(val node: Any) : ExpressionPrinter {
        /**
         * Actual type: String | KExpr<*> | PrintableObject
         * Type after dependency resolution: String | SingleExpressionPrinter
         * */
        private val parts = arrayListOf<Any>()
        var hasDependency = false
            private set

        val dependency: List<Any>
            get() = if (hasDependency) parts.filter { it is KExpr<*> || it is PrintableObject } else emptyList()

        override fun append(str: String) {
            parts.add(str)
        }

        override fun append(expr: KExpr<*>) {
            parts.add(expr)
            hasDependency = true
        }

        override fun append(obj: PrintableObject) {
            parts.add(obj)
            hasDependency = true
        }

        var length = 0
            private set

        fun textPartsNotShorterThan(minLength: Int): List<String> =
            parts.filterIsInstance<String>().filter { it.length >= minLength }

        fun replaceTextParts(replacements: Map<String, SingleExpressionPrinter>) {
            for (i in parts.indices) {
                val part = parts[i]
                if (part is String) replacements[part]?.let { parts[i] = it }
            }
        }

        fun resolveDependencies(printedExpressions: Map<Any, SingleExpressionPrinter>, lengthCap: Int) {
            if (hasDependency) {
                val currentParts = parts.toList()
                parts.clear()

                for (part in currentParts) {
                    if (part !is KExpr<*> && part !is PrintableObject) {
                        parts.add(part)
                        continue
                    }

                    val printer = printedExpressions[part] ?: error("Printer failed")
                    check(!printer.hasDependency) { "Printer has unresolved parts" }

                    parts.add(printer)
                }

                hasDependency = false
            }

            length = parts.fold(0) { total, part ->
                val partLength = when (part) {
                    is String -> part.length
                    is SingleExpressionPrinter -> part.length
                    else -> error("Unexpected printer part")
                }
                (total + partLength).coerceAtMost(lengthCap)
            }
        }

        fun printToBuffer(buffer: StringBuilder) {
            val printerStack = arrayListOf<Any>(this)
            while (printerStack.isNotEmpty()) {
                when (val element = printerStack.removeLast()) {
                    is String -> buffer.append(element)
                    is SingleExpressionPrinter -> {
                        check(!element.hasDependency) { "Printer has unresolved parts" }
                        printerStack.addAll(element.parts.asReversed())
                    }
                    else -> error("Unexpected printer part")
                }
            }
        }
    }

    companion object {
        const val DEFAULT_MIN_BINDING_LENGTH = 100
    }
}
