package io.ksmt.expr.printer

import io.ksmt.KContext
import io.ksmt.expr.KBvAddExpr
import io.ksmt.expr.KExpr
import io.ksmt.utils.getValue
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LetBindingSelectionTest {
    @Test
    fun bindsOnlyLongSharedExpressions() = with(KContext()) {
        val x by mkBvSort(256u)
        val y by mkBvSort(256u)
        val small = mkBvAddExpr(x, y)
        val big = (1..8).fold(small) { acc, i -> mkBvMulExpr(acc, mkBvAddExpr(x, mkBv(i, 256u))) }
        val root = mkAnd(small eq big, big eq mkBvAddExpr(small, big))
        val printed = root.toString()
        assertEquals(1, Regex("e!\\d+").findAll(printed).map { it.value }.toSet().size)
        assertFalse(printed.contains("(e!1 (bvadd x y))"))
        assertTrue(printed.startsWith("(let (\n(e!1 (bvmul"))
    }

    @Test
    fun numbersBindingsInDependencyOrder() = with(KContext(printerParams = PrinterParams(minLetBindingLength = 10))) {
        val x by mkBvSort(256u)
        val inner = mkBvAddExpr(x, x)
        val outer = mkBvMulExpr(inner, inner)
        val printed = mkBvSubExpr(outer, outer).toString()
        assertEquals("(let (\n(e!1 (bvadd x x))\n(e!2 (bvmul e!1 e!1))\n)\n(bvadd e!2 (bvneg e!2)))", printed)
    }

    @Test
    fun bindsLongTextOfAnExpressionEvenWhenItOccursOnce() = with(KContext()) {
        val x by mkBvSort(256u)
        val longName = "f" + "_".repeat(120)
        val f = mkFuncDecl(longName, mkBvSort(256u), listOf(mkBvSort(256u)))
        assertEquals("(let (\n(e!1 $longName)\n)\n(e!1 x))", f.apply(listOf(x)).toString())
    }

    @Test
    fun bindsEqualLongTextsOnce() = with(KContext()) {
        val x by mkBvSort(256u)
        val y by mkBvSort(256u)
        val longName = "f" + "_".repeat(120)
        val f = mkFuncDecl(longName, mkBvSort(256u), listOf(mkBvSort(256u)))
        val printed = (f.apply(listOf(x)) eq f.apply(listOf(y))).toString()
        assertTrue(printed.startsWith("(let (\n(e!1 $longName)\n)\n(= "))
        assertTrue(printed.contains("(e!1 x)") && printed.contains("(e!1 y)"))
        assertFalse(printed.contains("e!2"))
    }

    @Test
    fun bindsEveryObjectIncludingNestedOnes() = with(BoxingContext()) {
        val x by mkBvSort(32u)
        val y by mkBvSort(32u)
        val z by mkBvSort(32u)
        val printed = mkBvAddExprNoSimplify(mkBvAddExprNoSimplify(x, y), z).toString()
        assertEquals("(let (\n(e!1 box x)\n(e!2 box (add e!1 y))\n)\n(add e!2 z))", printed)
    }

    private class BoxingContext : KContext() {
        override val expressionPrintOverride = object : ExpressionPrintOverride {
            override fun tryPrint(expr: KExpr<*>, printer: ExpressionPrinter): Boolean {
                if (expr !is KBvAddExpr<*>) return false
                printer.append("(add ")
                printer.append(Box(expr.arg0))
                printer.append(" ")
                printer.append(expr.arg1)
                printer.append(")")
                return true
            }
        }
    }

    private data class Box(val inner: KExpr<*>) : PrintableObject {
        override fun print(printer: ExpressionPrinter) {
            printer.append("box ")
            printer.append(inner)
        }
    }
}
